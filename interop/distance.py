"""Compares the distance, label map, fast marching, Fourier, convolution, and
deconvolution operations of itk-rust with ITK.

usage: distance.py RUNNER WORKDIR
where RUNNER is the built `itk/examples/run_distance`.
"""
import itertools
import pathlib
import sys

import numpy as np
import itk

# common.py; appended, so that no script here shadows a standard module.
sys.path.append(str(pathlib.Path(__file__).resolve().parent))

from common import Check, TYPES

check = Check(seed=11)
rng = check.rng
SIZES = {2: [23, 19], 3: [17, 14, 11]}


def image_type(pixel, nd):
    return itk.Image[pixel, nd]


def arr(image):
    return itk.array_from_image(image)


def run_itk(cls, *images, template=None, **settings):
    """Updates one ITK filter, with an explicit template where given. Of the
    wrapped output types for an input type, float is preferred."""
    if template and template not in cls.keys():
        F = image_type(itk.F, images[0].GetImageDimension())
        keys = [k for k in cls.keys() if isinstance(k, tuple) and k[0] == template[0]]
        template = sorted(keys, key=lambda k: k[1] != F)[0] if keys else template[0]
    f = (cls[template] if template else cls).New(*images, **settings)
    f.Update()
    return f


def like(reference, array, dtype=None):
    """An image of array on the grid of reference."""
    out = itk.image_from_array(np.ascontiguousarray(array if dtype is None else array.astype(dtype)))
    out.CopyInformation(reference)
    return out


def blobs(dtype, nd, value=1, noise=0.01, spacing=None, direction=None, size=None):
    """A mask of two or three random ellipsoids and a few stray pixels."""
    size = size or SIZES[nd]
    shape = size[::-1]
    z = np.indices(shape).astype(float)
    mask = rng.random(shape) < noise
    for _ in range(3):
        centre = rng.uniform(0.2, 0.8, nd)
        radius = rng.uniform(0.12, 0.35, nd)
        mask |= sum(((z[k] - centre[k] * s) / (radius[k] * s)) ** 2 for k, s in enumerate(shape)) < 1
    return check.image(dtype, size, spacing=spacing, direction=direction, array=(mask * value).astype(dtype))


def brute(mask, sites, spacing):
    """The exact distance from every pixel to the nearest site."""
    points = np.argwhere(sites) * spacing[::-1]
    every = np.indices(mask.shape).reshape(mask.ndim, -1).T * spacing[::-1]
    out = np.full(len(every), np.inf)
    for start in range(0, len(points), 256):
        d = every[:, None, :] - points[None, start:start + 256, :]
        out = np.minimum(out, (d ** 2).sum(-1).min(1))
    return np.sqrt(out).reshape(mask.shape)


# Distance maps.
for nd, dtype in itertools.product((2, 3), TYPES):
    F = image_type(itk.F, nd)
    img = blobs(dtype, nd, value=7)
    path = check.path(img)
    spacing = np.array(img.GetSpacing())
    IT = type(img)
    for squared, inside, use in itertools.product((0, 1), (0, 1), (0, 1)):
        got = check.run("maurer", "maurer", [path], squared_distance=squared,
                        inside_is_positive=inside, use_image_spacing=use)
        want = run_itk(itk.SignedMaurerDistanceMapImageFilter, img, template=(IT, F),
                       SquaredDistance=bool(squared), InsideIsPositive=bool(inside),
                       UseImageSpacing=bool(use))
        if got:
            check.compare("maurer", got[0], want.GetOutput(), tol=1e-5, relative=True,
                          tag=(nd, dtype.__name__, squared, inside, use))

    # Danielsson: ours is exact, ITK's propagation can only overestimate.
    mask = arr(img) != 0
    exact = brute(mask, mask, spacing)
    got = check.run("danielsson", "danielsson", [path])
    want = run_itk(itk.DanielssonDistanceMapImageFilter, like(img, arr(img), np.float32), template=(F, F))
    if got:
        ours = arr(got[0]).astype(float)
        theirs = arr(want.GetOutput()).astype(float)
        check.compare("danielsson exact", got[0], exact, tol=1e-5, relative=True)
        check.expect("danielsson <= itk", bool((ours <= theirs + 1e-4 * (1 + theirs)).all()), (nd, dtype.__name__))
        agree = np.abs(ours - theirs) <= 1e-4 * (1 + theirs)
        check.expect("danielsson mostly itk", agree.mean() > 0.9, (nd, dtype.__name__, agree.mean()))
    voronoi = check.run("danielsson voronoi", "danielsson", [path], output="voronoi")
    offsets = [check.run("danielsson offset", "danielsson", [path], output="offset", axis=k) for k in range(nd)]
    if voronoi and all(offsets):
        index = np.indices(mask.shape)
        target = tuple(index[k] + arr(offsets[nd - 1 - k][0]) for k in range(nd))
        check.expect("offset reaches a site", bool(mask[target].all()), nd)
        check.expect("voronoi is the site's value", bool((arr(voronoi[0]) == arr(img)[target]).all()), nd)
        length = np.sqrt(sum(((target[k] - index[k]) * spacing[nd - 1 - k]) ** 2 for k in range(nd)))
        check.expect("offset length", bool(np.allclose(length, exact, atol=1e-9)), nd)

    # Signed Danielsson: the difference of two exact unsigned maps.
    ball = [o for o in itertools.product((-1, 0, 1), repeat=nd) if sum(map(abs, o)) <= 2]
    padded = np.pad(~mask, 1, constant_values=False)
    grown = np.zeros_like(mask)
    for o in ball:
        grown |= padded[tuple(slice(1 + d, 1 + d + n) for d, n in zip(o, mask.shape))]
    reference = exact - brute(mask, grown, spacing)
    for inside in (0, 1):
        got = check.run("signed danielsson", "signed-danielsson", [path], inside_is_positive=inside)
        want = run_itk(itk.SignedDanielssonDistanceMapImageFilter, like(img, arr(img), np.float32), template=(F, F),
                       InsideIsPositive=bool(inside))
        if got:
            sign = -1 if inside else 1
            check.compare("signed danielsson exact", got[0], sign * reference, tol=1e-5, relative=True)
            theirs = arr(want.GetOutput()).astype(float)
            agree = np.abs(arr(got[0]) - theirs) <= 1e-4 * (1 + np.abs(theirs))
            check.expect("signed danielsson mostly itk", agree.mean() > 0.9, (nd, dtype.__name__, agree.mean()))

# A background other than zero.
for nd in (2, 3):
    img = blobs(np.int16, nd, value=5)
    img = like(img, arr(img) + 3)
    got = check.run("maurer background", "maurer", [check.path(img)], background_value=3)
    want = run_itk(itk.SignedMaurerDistanceMapImageFilter, img,
                   template=(type(img), image_type(itk.F, nd)), BackgroundValue=3, SquaredDistance=False)
    if got:
        check.compare("maurer background", got[0], want.GetOutput(), tol=1e-5, relative=True)

# No boundary at all.
for value in (0, 1):
    img = check.image(np.uint8, [5, 4], array=np.full((4, 5), value, np.uint8))
    got = check.run("maurer uniform", "maurer", [check.path(img)])
    want = run_itk(itk.SignedMaurerDistanceMapImageFilter, img,
                   template=(type(img), image_type(itk.F, 2)), SquaredDistance=False)
    if got:
        check.compare("maurer uniform", got[0], want.GetOutput(), tol=1e-5, relative=True)

# Chamfer, iso-contour, and approximate signed distances.
for nd, trial in itertools.product((2, 3), range(3)):
    F = image_type(itk.F, nd)
    size = SIZES[nd]
    noisy = rng.normal(0, 3, size[::-1]).astype(np.float32)
    sparse = np.where(rng.random(size[::-1]) < 0.05, rng.uniform(-6, 6, size[::-1]), 50).astype(np.float32)
    signs = np.where(rng.random(size[::-1]) < 0.05, rng.uniform(-1, 1, size[::-1]),
                     np.where(rng.random(size[::-1]) < 0.5, 50, -50)).astype(np.float32)
    for name, values in (("noisy", noisy), ("sparse", sparse), ("signs", signs)):
        img = check.image(np.float32, size, array=values)
        for maximum in (3, 10, 100):
            got = check.run("chamfer", "chamfer", [check.path(img)], maximum_distance=maximum)
            f = itk.FastChamferDistanceImageFilter[F, F].New(img)
            f.SetMaximumDistance(maximum)
            f.Update()
            if got:
                check.compare("chamfer", got[0], f.GetOutput(), tol=1e-5, relative=True, tag=(nd, name, maximum))
    img = check.image(np.float32, size, array=noisy)
    got = check.run("iso contour", "iso-contour", [check.path(img)], level=0.3, far_value=20)
    want = run_itk(itk.IsoContourDistanceImageFilter, img, template=(F, F), LevelSetValue=0.3, FarValue=20)
    if got:
        check.compare("iso contour", got[0], want.GetOutput(), tol=1e-4, relative=True, tag=nd)

    # ITK mixes millimetres next to the boundary with pixel steps elsewhere,
    # so the two agree for unit spacing, which is what is compared.
    img = blobs(np.float32, nd, noise=0.0, spacing=[1.0] * nd)
    for inside, outside in ((1, 0), (0, 1)):
        values = arr(img) if inside == 1 else 1 - arr(img)
        two = like(img, values)
        try:
            want = run_itk(itk.ApproximateSignedDistanceMapImageFilter, two, template=(F, F),
                           InsideValue=inside, OutsideValue=outside)
        except RuntimeError:
            continue
        got = check.run("approximate signed", "approximate-signed", [check.path(two)],
                        inside_value=inside, outside_value=outside)
        if got:
            check.compare("approximate signed", got[0], want.GetOutput(), tol=1e-4, relative=True, tag=(nd, inside))

# Hausdorff and contour mean distances.
for nd, dtype, trial in itertools.product((2, 3), (np.int16, np.float32), range(3)):
    a = blobs(dtype, nd)
    b = like(a, arr(blobs(dtype, nd)))
    paths = [check.path(a), check.path(b)]
    T = type(a)
    for use in (0, 1):
        for name, cls, getters in (
            ("hausdorff", itk.HausdorffDistanceImageFilter,
             ("GetHausdorffDistance", "GetAverageHausdorffDistance")),
            ("directed-hausdorff", itk.DirectedHausdorffDistanceImageFilter,
             ("GetDirectedHausdorffDistance", "GetAverageHausdorffDistance")),
            ("contour-mean", itk.ContourMeanDistanceImageFilter, ("GetMeanDistance",)),
            ("contour-directed-mean", itk.ContourDirectedMeanDistanceImageFilter,
             ("GetContourDirectedMeanDistance",)),
        ):
            f = cls[T, T].New(a, b)
            f.SetUseImageSpacing(bool(use))
            f.Update()
            got = check.run(name, name, paths, use_image_spacing=use)
            if got:
                values = [float(v) for v in got[1].split()]
                for value, getter in zip(values, getters):
                    expected = getattr(f, getter)()
                    check.expect(name, abs(value - expected) <= 1e-5 * (1 + expected),
                                 (nd, dtype.__name__, use, getter, value, expected))


# Label statistics.
def table(text):
    out = {}
    for line in text.splitlines():
        label, key, values = line.split(" ", 2)
        out.setdefault(int(label), {})[key] = np.array([float(v) for v in values.split(",")])
    return out


def scalar(v):
    return np.array([float(v)])


def label_image(nd, dtype=np.uint8, spacing=None, direction=None):
    """Blobs, each connected part with its own label, and a blob of two parts."""
    base = blobs(dtype, nd, noise=0.005, spacing=spacing, direction=direction)
    out = np.zeros(arr(base).shape, dtype)
    for label in (1, 2, 5, 9):
        out[arr(blobs(dtype, nd, noise=0.0)) != 0] = label
    out[tuple([0] * nd)] = 9
    return like(base, out)


def same_axes(name, got, want, moments, tag):
    """Eigenvectors agree up to sign where their moments are separate."""
    nd = len(moments)
    got = got.reshape(nd, nd)
    for k in range(nd):
        gap = min([abs(moments[k] - moments[j]) for j in range(nd) if j != k])
        if gap > 1e-6 * max(abs(moments).max(), 1e-12):
            check.expect(name, abs(abs(got[k] @ want[k]) - 1) < 1e-6, (tag, k, got[k], want[k]))


def close(name, got, want, tag, tol=1e-6):
    want = np.asarray(want, float).ravel()
    ok = got.shape == want.shape and np.allclose(got, want, rtol=tol, atol=tol, equal_nan=True)
    check.expect(name, ok, (tag, got, want))


def identity(nd):
    return np.eye(nd)


for nd, dtype, oblique in itertools.product((2, 3), TYPES, (False, True)):
    labels = label_image(nd, direction=None if oblique else identity(nd))
    values = check.image(dtype, SIZES[nd]) if dtype != np.float32 else check.image(dtype, SIZES[nd])
    feature = like(labels, arr(values))
    LM = itk.LabelMap[itk.StatisticsLabelObject[itk.UL, nd]]
    f = itk.LabelImageToStatisticsLabelMapFilter[type(labels), type(feature), LM].New()
    f.SetInput1(labels)
    f.SetInput2(feature)
    f.SetComputeFeretDiameter(True)
    f.Update()
    got = check.run("statistics", "intensity-statistics", [check.path(labels), check.path(feature)], feret=1)
    if not got:
        continue
    ours = table(got[1])
    theirs = f.GetOutput()
    check.expect("statistics labels", sorted(ours) == sorted(theirs.GetLabels()), (sorted(ours), theirs.GetLabels()))
    for label, mine in ours.items():
        o = theirs.GetLabelObject(label)
        tag = (nd, dtype.__name__, oblique, label)
        moments = np.array(list(o.GetPrincipalMoments()))
        # A flat object has a zero moment, where ITK can keep a rounding
        # residue and report a huge ratio; zero is reported here.
        flat = moments[0] <= 1e-9 * max(moments[-1], 1e-30)
        for key in ("NumberOfPixels", "PhysicalSize", "NumberOfPixelsOnBorder", "PerimeterOnBorder",
                    "EquivalentSphericalRadius", "EquivalentSphericalPerimeter",
                    "Perimeter", "Roundness", "PerimeterOnBorderRatio", "FeretDiameter", "Minimum",
                    "Maximum", "Sum", "Mean", "Variance", "StandardDeviation", "Skewness", "Kurtosis"):
            close("stat " + key, mine[key], scalar(getattr(o, "Get" + key)()), tag, tol=1e-5)
        if not flat:
            for key in ("Elongation", "Flatness"):
                close("stat " + key, mine[key], scalar(getattr(o, "Get" + key)()), tag, tol=1e-5)
        close("stat Median", mine["Median"], scalar(o.GetMedian()), tag, tol=1e-5)
        close("stat Centroid", mine["Centroid"], list(o.GetCentroid()), tag)
        region = o.GetBoundingBox()
        close("stat BoundingBox", mine["BoundingBox"], list(region.GetIndex()) + list(region.GetSize()), tag)
        close("stat MinimumIndex", mine["MinimumIndex"], list(o.GetMinimumIndex()), tag)
        close("stat MaximumIndex", mine["MaximumIndex"], list(o.GetMaximumIndex()), tag)
        close("stat CenterOfGravity", mine["CenterOfGravity"], list(o.GetCenterOfGravity()), tag, tol=1e-5)
        close("stat PrincipalMoments", mine["PrincipalMoments"], moments, tag)
        if not flat:
            close("stat EquivalentEllipsoidDiameter", mine["EquivalentEllipsoidDiameter"],
                  list(o.GetEquivalentEllipsoidDiameter()), tag, tol=1e-5)
        same_axes("stat PrincipalAxes", mine["PrincipalAxes"], itk.array_from_matrix(o.GetPrincipalAxes()), moments, tag)
        # ITK adds the spread of a pixel along the physical axes, not the
        # image's, so the weighted moments agree only without rotation.
        if not oblique:
            weighted = np.array(list(o.GetWeightedPrincipalMoments()))
            close("stat WeightedPrincipalMoments", mine["WeightedPrincipalMoments"], weighted, tag, tol=1e-5)
            close("stat WeightedElongation", mine["WeightedElongation"], scalar(o.GetWeightedElongation()), tag, tol=1e-5)
            close("stat WeightedFlatness", mine["WeightedFlatness"], scalar(o.GetWeightedFlatness()), tag, tol=1e-5)
            same_axes("stat WeightedPrincipalAxes", mine["WeightedPrincipalAxes"],
                      itk.array_from_matrix(o.GetWeightedPrincipalAxes()), weighted, tag)

# Medians from a histogram with other numbers of bins.
for bins, dtype in itertools.product((None, 4, 64, 1000), TYPES + [np.float64]):
    labels = label_image(2)
    feature = like(labels, arr(check.image(dtype, SIZES[2])))
    LM = itk.LabelMap[itk.StatisticsLabelObject[itk.UL, 2]]
    f = itk.LabelImageToStatisticsLabelMapFilter[type(labels), type(feature), LM].New()
    f.SetInput1(labels)
    f.SetInput2(feature)
    if bins:
        f.SetNumberOfBins(bins)
    f.Update()
    got = check.run("median bins", "intensity-statistics", [check.path(labels), check.path(feature)], bins=bins or 0)
    if got:
        for label, mine in table(got[1]).items():
            close("median bins", mine["Median"], scalar(f.GetOutput().GetLabelObject(label).GetMedian()),
                  (bins, dtype.__name__, label), tol=1e-5)


# Opening, keeping, and relabelling by attribute. ITK's label filters default
# to the lowest pixel value as background, which for a signed type makes the
# zeros an object; zero is the background here, so it is set.
def distinct(labels, feature, attribute):
    """The attribute values per label, to see that no two tie."""
    got = check.run("attribute values", "intensity-statistics", [check.path(labels), check.path(feature)], feret=1)
    return sorted(float(v[attribute][0]) for v in table(got[1]).values())


def between(values):
    """A threshold near the middle that no value sits on."""
    gaps = [(a + b) / 2 for a, b in zip(values, values[1:]) if abs(a - b) > 1e-6 * (1 + abs(a))]
    return gaps[len(gaps) // 2] if gaps else values[0] / 2 - 1


def tied(values):
    return any(abs(a - b) <= 1e-9 * (1 + abs(a)) for a, b in zip(values, values[1:]))


for nd, dtype in itertools.product((2, 3), (np.uint8, np.uint16, np.int16)):
    labels = label_image(nd, dtype)
    feature = like(labels, arr(check.image(np.float32, SIZES[nd])))
    paths = [check.path(labels), check.path(feature)]
    T, U = type(labels), type(feature)
    for attribute in ("NumberOfPixels", "PhysicalSize", "Perimeter", "Roundness", "Elongation",
                      "NumberOfPixelsOnBorder", "FeretDiameter", "Label"):
        values = distinct(labels, feature, attribute) if attribute != "Label" else [1, 2, 5, 9]
        lam = between(values)
        for reverse in (0, 1):
            f = itk.LabelShapeOpeningImageFilter[T].New(labels)
            f.SetBackgroundValue(0)
            f.SetAttribute(attribute)
            f.SetLambda(lam)
            f.SetReverseOrdering(bool(reverse))
            f.Update()
            got = check.run("shape opening", "shape-opening", [paths[0]], attribute=attribute, reverse=reverse,
                            **{"lambda": lam})
            if got:
                check.compare("shape opening", got[0], f.GetOutput(), tag=(nd, attribute, reverse))
            if tied(values):
                continue
            f = itk.LabelShapeKeepNObjectsImageFilter[T].New(labels)
            f.SetBackgroundValue(0)
            f.SetAttribute(attribute)
            f.SetNumberOfObjects(2)
            f.SetReverseOrdering(bool(reverse))
            f.Update()
            got = check.run("shape keep", "shape-keep", [paths[0]], attribute=attribute, number=2, reverse=reverse)
            if got:
                check.compare("shape keep", got[0], f.GetOutput(), tag=(nd, attribute, reverse))
    for reverse in (0, 1):
        for attribute in ("NumberOfPixels", "Roundness"):
            if dtype != np.uint16:
                try:
                    f = itk.ShapeRelabelImageFilter[T].New(labels)
                    f.SetBackgroundValue(0)
                    f.SetAttribute(attribute)
                    f.SetReverseOrdering(bool(reverse))
                    f.Update()
                except (KeyError, itk.TemplateTypeError):
                    continue
                if not tied(distinct(labels, feature, attribute)):
                    got = check.run("shape relabel", "shape-relabel", [paths[0]], attribute=attribute, reverse=reverse)
                    if got:
                        check.compare("shape relabel", got[0], f.GetOutput(), tag=(nd, attribute, reverse))
    for attribute in ("Mean", "Maximum", "Sum", "StandardDeviation", "NumberOfPixels"):
        values = distinct(labels, feature, attribute)
        lam = between(values)
        for reverse in (0, 1):
            if (T, U) in itk.LabelStatisticsOpeningImageFilter.keys():
                f = itk.LabelStatisticsOpeningImageFilter[T, U].New()
                f.SetBackgroundValue(0)
                f.SetInput1(labels)
                f.SetInput2(feature)
                f.SetAttribute(attribute)
                f.SetLambda(lam)
                f.SetReverseOrdering(bool(reverse))
                f.Update()
                got = check.run("statistics opening", "statistics-opening", paths, attribute=attribute,
                                reverse=reverse, **{"lambda": lam})
                if got:
                    check.compare("statistics opening", got[0], f.GetOutput(), tag=(nd, attribute, reverse))
            if not tied(values) and (T, U) in itk.LabelStatisticsKeepNObjectsImageFilter.keys():
                f = itk.LabelStatisticsKeepNObjectsImageFilter[T, U].New()
                f.SetBackgroundValue(0)
                f.SetInput1(labels)
                f.SetInput2(feature)
                f.SetAttribute(attribute)
                f.SetNumberOfObjects(2)
                f.SetReverseOrdering(bool(reverse))
                f.Update()
                got = check.run("statistics keep", "statistics-keep", paths, attribute=attribute, number=2,
                                reverse=reverse)
                if got:
                    check.compare("statistics keep", got[0], f.GetOutput(), tag=(nd, attribute, reverse))
            if not tied(values) and (T, U) in itk.StatisticsRelabelImageFilter.keys():
                f = itk.StatisticsRelabelImageFilter[T, U].New()
                f.SetBackgroundValue(0)
                f.SetInput1(labels)
                f.SetInput2(feature)
                f.SetAttribute(attribute)
                f.SetReverseOrdering(bool(reverse))
                f.Update()
                got = check.run("statistics relabel", "statistics-relabel", paths, attribute=attribute, reverse=reverse)
                if got:
                    check.compare("statistics relabel", got[0], f.GetOutput(), tag=(nd, attribute, reverse))

# Binary images: attributes of their connected objects.
for nd, dtype, connected in itertools.product((2, 3), (np.uint8, np.int16), (0, 1)):
    fg = 200
    img = blobs(dtype, nd, value=fg, noise=0.03)
    values = arr(img).copy()
    values[(values == 0) & (rng.random(values.shape) < 0.05)] = 7
    img = like(img, values)
    feature = like(img, arr(check.image(np.float32, SIZES[nd])))
    paths = [check.path(img), check.path(feature)]
    T, U = type(img), type(feature)
    options = dict(foreground=fg, fully_connected=connected)
    for reverse, background in itertools.product((0, 1), (0, 3)):
        f = itk.BinaryShapeOpeningImageFilter[T].New(img, ForegroundValue=fg, BackgroundValue=background,
                                                     Lambda=5, ReverseOrdering=bool(reverse),
                                                     FullyConnected=bool(connected))
        f.Update()
        got = check.run("binary shape opening", "binary-shape-opening", paths[:1], background=background,
                        reverse=reverse, **{"lambda": 5}, **options)
        if got:
            check.compare("binary shape opening", got[0], f.GetOutput(), tag=(nd, reverse, background))
        # ITK picks among objects of equal size arbitrarily, so keep only the
        # largest or compare the number of pixels kept.
        f = itk.BinaryShapeKeepNObjectsImageFilter[T].New(img, ForegroundValue=fg, BackgroundValue=background,
                                                          NumberOfObjects=2, ReverseOrdering=bool(reverse),
                                                          FullyConnected=bool(connected))
        f.Update()
        got = check.run("binary shape keep", "binary-shape-keep", paths[:1], background=background,
                        reverse=reverse, number=2, **options)
        if got:
            kept, theirs = arr(got[0]), arr(f.GetOutput())
            check.expect("binary shape keep count", (kept == fg).sum() == (theirs == fg).sum(),
                         (nd, reverse, (kept == fg).sum(), (theirs == fg).sum()))
            check.expect("binary shape keep others", bool(((kept == 7) == (theirs == 7)).all()), nd)
        if (T, U) in itk.BinaryStatisticsOpeningImageFilter.keys():
            f = itk.BinaryStatisticsOpeningImageFilter[T, U].New()
            f.SetInput1(img)
            f.SetInput2(feature)
            f.SetForegroundValue(fg)
            f.SetBackgroundValue(background)
            f.SetLambda(float(np.median(arr(feature))))
            f.SetReverseOrdering(bool(reverse))
            f.SetFullyConnected(bool(connected))
            f.Update()
            got = check.run("binary statistics opening", "binary-statistics-opening", paths, background=background,
                            reverse=reverse, **{"lambda": float(np.median(arr(feature)))}, **options)
            if got:
                check.compare("binary statistics opening", got[0], f.GetOutput(), tag=(nd, reverse, background))
            f = itk.BinaryStatisticsKeepNObjectsImageFilter[T, U].New()
            f.SetInput1(img)
            f.SetInput2(feature)
            f.SetForegroundValue(fg)
            f.SetBackgroundValue(background)
            f.SetNumberOfObjects(3)
            f.SetReverseOrdering(bool(reverse))
            f.SetFullyConnected(bool(connected))
            f.Update()
            got = check.run("binary statistics keep", "binary-statistics-keep", paths, background=background,
                            reverse=reverse, number=3, **options)
            if got:
                check.compare("binary statistics keep", got[0], f.GetOutput(), tag=(nd, reverse, background))
    # Objects that do not touch the border, and reconstruction from markers.
    f = itk.BinaryGrindPeakImageFilter[T].New(img, ForegroundValue=fg, FullyConnected=bool(connected))
    f.Update()
    got = check.run("grind peak", "grind-peak", paths[:1], **options)
    if got:
        check.compare("grind peak", got[0], f.GetOutput(), tag=nd)
    marker_values = arr(blobs(dtype, nd, value=fg, noise=0.02)).copy()
    marker = like(img, marker_values)
    for cls, operation in ((itk.BinaryReconstructionByDilationImageFilter, "reconstruction-dilation"),
                           (itk.BinaryReconstructionByErosionImageFilter, "reconstruction-erosion")):
        f = cls[T].New()
        f.SetMarkerImage(marker)
        f.SetMaskImage(img)
        f.SetForegroundValue(fg)
        f.SetBackgroundValue(0)
        f.SetFullyConnected(bool(connected))
        f.Update()
        got = check.run(operation, operation, [check.path(marker), paths[0]], **options)
        if got:
            check.compare(operation, got[0], f.GetOutput(), tag=(nd, connected))
    f = itk.BinaryNotImageFilter[T].New(img, ForegroundValue=fg, BackgroundValue=3)
    f.Update()
    got = check.run("binary not", "binary-not", paths[:1], foreground=fg, background=3)
    if got:
        check.compare("binary not", got[0], f.GetOutput())

# Label map filters.
for nd, dtype in itertools.product((2, 3), (np.uint8, np.uint16)):
    labels = label_image(nd, dtype)
    feature = like(labels, arr(check.image(dtype, SIZES[nd])))
    path = check.path(labels)
    T = type(labels)
    source = itk.LabelImageToShapeLabelMapFilter.New(labels)
    source.Update()
    M = type(source.GetOutput())

    def through(cls, setup=None):
        source = itk.LabelImageToShapeLabelMapFilter.New(labels)
        f = cls[M].New(source.GetOutput())
        f.SetInPlace(False) if hasattr(f, "SetInPlace") else None
        if setup:
            setup(f)
        out = itk.LabelMapToLabelImageFilter[M, T].New(f.GetOutput())
        out.Update()
        return out.GetOutput()

    def changes(f):
        f.SetChange(9, 2)
        f.SetChange(2, 20)
        f.SetChange(5, 0)

    got = check.run("change labels", "change-labels", [path], changes=[9, 2, 2, 20, 5, 0])
    if got:
        check.compare("change labels", got[0], through(itk.ChangeLabelLabelMapFilter, changes))
    got = check.run("relabel labels", "relabel-labels", [path])
    if got:
        check.compare("relabel labels", got[0], through(itk.RelabelLabelMapFilter))
    got = check.run("aggregate labels", "aggregate-labels", [path])
    if got:
        check.compare("aggregate labels", got[0], through(itk.AggregateLabelMapFilter))
    for negated, label in itertools.product((0, 1), (2, 5)):
        f = itk.LabelMapMaskImageFilter[M, T].New()
        f.SetInput(source.GetOutput())
        f.SetFeatureImage(feature)
        f.SetLabel(label)
        f.SetNegated(bool(negated))
        f.SetBackgroundValue(3)
        f.Update()
        got = check.run("label mask", "label-mask", [path, check.path(feature)], label=label, negated=negated,
                        background=3)
        if got:
            check.compare("label mask", got[0], f.GetOutput(), tag=(nd, label, negated))
    for border in (0, 2):
        inner = arr(labels).copy()
        for axis in range(nd):
            for edge in (0, 1, -1, -2, -3):
                inner[tuple(edge if k == axis else slice(None) for k in range(nd))] = 0
        cropped = like(labels, inner)
        source_c = itk.LabelImageToShapeLabelMapFilter.New(cropped)
        f = itk.AutoCropLabelMapFilter[M].New(source_c.GetOutput())
        size = itk.Size[nd]()
        size.Fill(border)
        f.SetCropBorder(size)
        out = itk.LabelMapToLabelImageFilter[M, T].New(f.GetOutput())
        out.Update()
        want = out.GetOutput()
        got = check.run("auto crop", "auto-crop", [check.path(cropped)], border=[border] * nd)
        if got:
            # ITK keeps the origin and starts the region at an index; here
            # pixel zero of the result is the first pixel of the crop.
            index = want.GetLargestPossibleRegion().GetIndex()
            check.compare("auto crop", got[0], arr(want), tag=(nd, border))
            origin = want.TransformIndexToPhysicalPoint(index)
            check.expect("auto crop origin", bool(np.allclose(got[0].GetOrigin(), origin, atol=1e-5)), nd)

# Fast marching.
def node_container(points, nd):
    container = itk.VectorContainer[itk.UI, itk.LevelSetNode[itk.F, nd]].New()
    container.Initialize()
    for k, (position, value) in enumerate(points):
        node = itk.LevelSetNode[itk.F, nd]()
        node.SetValue(float(value))
        index = itk.Index[nd]()
        for d in range(nd):
            index[d] = int(position[d])
        node.SetIndex(index)
        container.InsertElement(k, node)
    return container


def flat(points):
    return [v for position, value in points for v in [*(int(p) for p in position), value]]


for nd, trial in itertools.product((2, 3), range(6)):
    size = SIZES[nd]
    F = image_type(itk.F, nd)
    speed = rng.uniform(0.2, 3, size[::-1]).astype(np.float32)
    if trial % 3 == 2:
        speed[rng.random(speed.shape) < 0.2] = 0
    img = check.image(np.float32, size, array=speed)
    path = check.path(img)
    points = [tuple(rng.integers(0, s) for s in size) for _ in range(6)]
    seeds = [(p, float(rng.uniform(0, 3))) for p in points[:3]]
    alive = [(p, float(rng.uniform(-1, 1))) for p in points[3:]] if trial % 3 == 0 else []
    options = {"trial": flat(seeds)}
    if alive:
        options["alive"] = flat(alive)
    f = itk.FastMarchingImageFilter[F, F].New()
    f.SetInput(img)
    f.SetTrialPoints(node_container(seeds, nd))
    if alive:
        f.SetAlivePoints(node_container(alive, nd))
    if trial % 2:
        f.SetStoppingValue(6.0)
        options["stopping_value"] = 6
    if trial >= 3:
        f.SetNormalizationFactor(2.0)
        options["normalization_factor"] = 2
    f.Update()
    got = check.run("fast marching", "march", [path], **options)
    if got:
        check.compare("fast marching", got[0], f.GetOutput(), tol=1e-5, relative=True,
                      region=arr(f.GetOutput()) < 1e37, tag=(nd, trial))
        check.expect("fast marching unreached", bool(((arr(got[0]) > 1e37) == (arr(f.GetOutput()) > 1e37)).all()), (nd, trial))

    g = itk.FastMarchingUpwindGradientImageFilter[F, F].New()
    g.SetInput(img)
    g.SetTrialPoints(node_container(seeds, nd))
    g.SetGenerateGradientImage(True)
    if trial % 2:
        g.SetStoppingValue(6.0)
    g.Update()
    options = {"trial": flat(seeds)}
    if trial % 2:
        options["stopping_value"] = 6
    gradient = itk.array_from_image(g.GetGradientImage())
    for axis in range(nd):
        got = check.run("upwind gradient", "march-gradient", [path], axis=axis, **options)
        if got:
            check.compare("upwind gradient", got[0], gradient[..., axis], tol=1e-4, tag=(nd, trial, axis))

# Extension values. ITK's are 8-bit and truncated at every step, so they can
# only be lower than the exact ones, by less than one for each pixel on the way
# from the seed. It also ignores the spacing, so ITK is compared with unit
# spacing only. With any spacing the result must satisfy the upwind form of
# grad(value) . grad(time) = 0 on the arrival times that ITK computes.
def upwind_residual(values, times, spacing, seeds):
    worst = 0.0
    fixed = {tuple(int(v) for v in p[::-1]) for p, _ in seeds}
    for p in np.ndindex(times.shape):
        if p in fixed:
            continue
        total = weights = 0.0
        for axis in range(times.ndim):
            near = []
            for step in (-1, 1):
                q = list(p)
                q[axis] += step
                if 0 <= q[axis] < times.shape[axis]:
                    near.append(tuple(q))
            q = min(near, key=lambda r: times[r])
            if times[q] < times[p]:
                w = (times[p] - times[q]) / spacing[times.ndim - 1 - axis] ** 2
                total += w * values[q]
                weights += w
        worst = max(worst, abs(values[p] - total / weights))
    return worst


for nd, trial, unit in itertools.product((2, 3), range(3), (True, False)):
    size = SIZES[nd]
    F = image_type(itk.F, nd)
    speed = (np.ones(size[::-1]) if trial == 0 else rng.uniform(0.2, 3, size[::-1])).astype(np.float32)
    img = check.image(np.float32, size, array=speed, spacing=[1.0] * nd if unit else None)
    path = check.path(img)
    seeds = [(tuple(rng.integers(0, s) for s in size), 0.0) for _ in range(2)]
    values = [40, 200]
    f = itk.FastMarchingExtensionImageFilter[F, itk.UC, 1, F].New()
    f.SetInput(img)
    f.SetTrialPoints(node_container(seeds, nd))
    container = itk.VectorContainer[itk.UI, itk.Vector[itk.UC, 1]].New()
    container.Initialize()
    for k, value in enumerate(values):
        item = itk.Vector[itk.UC, 1]()
        item[0] = value
        container.InsertElement(k, item)
    f.SetAuxiliaryTrialValues(container)
    f.Update()
    got = check.run("extension", "march-extension", [path], trial=flat(seeds), trial_values=values)
    if got:
        residual = upwind_residual(arr(got[0]), arr(f.GetOutput()).astype(float), np.array(img.GetSpacing()), seeds)
        check.expect("extension equation", residual < 1e-2, (nd, trial, unit, residual))
        if unit:
            lower = arr(got[0]) - itk.array_from_image(f.GetAuxiliaryImage(0)).astype(float)
            check.expect("extension", bool(lower.min() > -1e-9 and lower.max() < sum(size)),
                         (nd, trial, lower.min(), lower.max()))

# Fourier transforms. ITK's default transforms take only sizes with prime
# factors 2, 3, and 5, so those are compared with ITK; other sizes with NumPy.
def complex_parts(image, nd):
    T = type(image)
    R = image_type(itk.D, nd)
    re = itk.ComplexToRealImageFilter[T, R].New(image)
    im = itk.ComplexToImaginaryImageFilter[T, R].New(image)
    re.Update()
    im.Update()
    return re.GetOutput(), im.GetOutput()


def to_complex(real, imaginary, nd):
    f = itk.ComposeImageFilter[image_type(itk.D, nd), image_type(itk.complex[itk.D], nd)].New()
    f.SetInput1(real)
    f.SetInput2(imaginary)
    f.Update()
    return f.GetOutput()


def both(name, operation, inputs, want, tag, geometry=True, **options):
    """Compares the two parts of a complex result."""
    for part, expected in zip(("real", "imaginary"), want):
        got = check.run(name, operation, inputs, part=part, **options)
        if got:
            if isinstance(expected, np.ndarray):
                check.compare(name, got[0], expected, tol=1e-9, relative=True, tag=(tag, part))
            else:
                scale = max(np.abs(arr(want[0])).max(), 1.0)
                check.compare(name, got[0], expected, tol=1e-9 * scale, tag=(tag, part), geometry=geometry)


for nd, dtype, size_kind in itertools.product((2, 3), TYPES, (0, 1)):
    size = {2: [[16, 15], [20, 9]], 3: [[12, 10, 9], [8, 5, 6]]}[nd][size_kind]
    D = image_type(itk.D, nd)
    CD = image_type(itk.complex[itk.D], nd)
    img = check.image(dtype, size)
    path = check.path(img)
    double = like(img, arr(img), np.float64)
    f = itk.ForwardFFTImageFilter[D, CD].New(double)
    f.Update()
    spectrum = complex_parts(f.GetOutput(), nd)
    both("forward fft", "forward-fft", [path], spectrum, (nd, dtype.__name__, size))
    paths = [check.path(spectrum[0]), check.path(spectrum[1])]
    got = check.run("inverse fft", "inverse-fft", paths)
    if got:
        check.compare("inverse fft", got[0], double, tol=1e-9, relative=True, tag=(nd, size))
    h = itk.RealToHalfHermitianForwardFFTImageFilter[D, CD].New(double)
    h.Update()
    half = complex_parts(h.GetOutput(), nd)
    # ITK drops the grid of a half spectrum.
    both("half forward fft", "half-forward-fft", [path], half, (nd, size), geometry=False)
    half_paths = [check.path(half[0]), check.path(half[1])]
    got = check.run("half inverse fft", "half-inverse-fft", half_paths, odd=size[0] % 2)
    if got:
        check.compare("half inverse fft", got[0], arr(img).astype(float), tol=1e-9, relative=True, tag=(nd, size))
    full = itk.HalfToFullHermitianImageFilter[CD].New(h.GetOutput())
    full.SetActualXDimensionIsOdd(bool(size[0] % 2))
    full.Update()
    both("half to full", "half-to-full", half_paths, [arr(p) for p in complex_parts(full.GetOutput(), nd)],
         (nd, size), odd=size[0] % 2)
    back = itk.FullToHalfHermitianImageFilter[CD].New(f.GetOutput())
    back.Update()
    both("full to half", "full-to-half", paths, [arr(p) for p in complex_parts(back.GetOutput(), nd)], (nd, size))

    # Complex input, forward and inverse, all axes and one.
    other = like(double, arr(check.image(np.float32, size)), np.float64)
    z = to_complex(double, other, nd)
    z_paths = [check.path(double), check.path(other)]
    for inverse in (0, 1):
        f = itk.ComplexToComplexFFTImageFilter[CD].New(z)
        f.SetTransformDirection(2 if inverse else 1)
        f.Update()
        both("complex fft", "complex-fft", z_paths, complex_parts(f.GetOutput(), nd), (nd, inverse), inverse=inverse)
        for axis in range(nd):
            f = itk.ComplexToComplex1DFFTImageFilter[CD].New(z)
            f.SetTransformDirection(2 if inverse else 1)
            f.SetDirection(axis)
            f.Update()
            both("complex fft 1d", "complex-fft-1d", z_paths, complex_parts(f.GetOutput(), nd), (nd, axis, inverse),
                 inverse=inverse, axis=axis)
    for axis in range(nd):
        f = itk.Forward1DFFTImageFilter[D, CD].New(double)
        f.SetDirection(axis)
        f.Update()
        parts = complex_parts(f.GetOutput(), nd)
        both("forward fft 1d", "forward-fft-1d", [path], parts, (nd, axis), axis=axis)
        got = check.run("inverse fft 1d", "inverse-fft-1d", [check.path(parts[0]), check.path(parts[1])], axis=axis)
        if got:
            check.compare("inverse fft 1d", got[0], double, tol=1e-9, relative=True, tag=(nd, axis))

    for inverse in (0, 1):
        f = itk.FFTShiftImageFilter[type(img), type(img)].New(img, Inverse=bool(inverse))
        f.Update()
        got = check.run("fft shift", "fft-shift", [path], inverse=inverse)
        if got:
            check.compare("fft shift", got[0], f.GetOutput(), tag=(nd, inverse))

# Any length, against NumPy.
for size in ([7, 11], [13, 1], [97, 3], [3, 31], [17, 6, 7], [5, 4, 3, 7]):
    array = rng.normal(size=size[::-1])
    img = check.image(np.float64, size, array=array, direction=identity(len(size)))
    want = np.fft.fftn(array)
    both("any length fft", "forward-fft", [check.path(img)], [want.real, want.imag], size)

# Padding to lengths with small prime factors.
for nd, dtype, factor in itertools.product((2, 3), TYPES, (2, 3, 5, 13)):
    size = [[11, 7], [23, 31]][int(factor > 3)] if nd == 2 else [7, 11, 13]
    img = check.image(dtype, size)
    path = check.path(img)
    for name, condition in (("neumann", None), ("zero", itk.ConstantBoundaryCondition[type(img)]()),
                            ("periodic", itk.PeriodicBoundaryCondition[type(img)]())):
        f = itk.FFTPadImageFilter[type(img)].New(img)
        f.SetSizeGreatestPrimeFactor(factor)
        if condition:
            f.SetBoundaryCondition(condition)
        f.Update()
        want = f.GetOutput()
        got = check.run("fft pad", "fft-pad", [path], factor=factor, boundary=name)
        if got:
            # ITK keeps the origin and starts the region below zero.
            check.compare("fft pad", got[0], arr(want), tag=(nd, factor, name))
            origin = want.TransformIndexToPhysicalPoint(want.GetLargestPossibleRegion().GetIndex())
            check.expect("fft pad origin", bool(np.allclose(got[0].GetOrigin(), origin, atol=1e-5)), (nd, factor))

# Convolution. ITK truncates integer results and this rounds, so integer images
# are compared with ITK's result on the same values as doubles, rounded.
def kernel_image(size, like_image, values=None):
    """A kernel on the image's grid; size is in ITK order and no axis is 1
    (itk.image_from_array would transpose such an array)."""
    if values is None:
        values = rng.uniform(0.1, 1.0, size[::-1])
    out = itk.image_from_array(np.ascontiguousarray(values))
    out.SetSpacing(like_image.GetSpacing())
    out.SetOrigin(like_image.GetOrigin())
    out.SetDirection(like_image.GetDirection())
    return out


def rounded(values, dtype):
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.sign(values) * np.floor(np.abs(values) + 0.5), info.min, info.max)
    return values


def boundary_condition(name, T):
    if name == "zero":
        return itk.ConstantBoundaryCondition[T]()
    if name == "periodic":
        return itk.PeriodicBoundaryCondition[T]()
    return None


KERNELS = {2: [[3, 3], [5, 4], [2, 6]], 3: [[3, 3, 3], [4, 2, 5], [5, 5, 2]]}
for nd, dtype in itertools.product((2, 3), TYPES):
    D = image_type(itk.D, nd)
    img = check.image(dtype, SIZES[nd])
    double = like(img, arr(img), np.float64)
    path = check.path(img)
    for (k, size), (name, normalize, valid) in itertools.product(
            enumerate(KERNELS[nd]),
            (("neumann", 0, 0), ("neumann", 1, 1), ("zero", 0, 0), ("periodic", 1, 0))):
        kernel = kernel_image(size, double)
        paths = [path, check.path(kernel)]
        for operation, cls in (("convolution", itk.ConvolutionImageFilter),
                               ("fft-convolution", itk.FFTConvolutionImageFilter)):
            f = cls.New(double)
            f.SetKernelImage(kernel)
            f.SetNormalize(bool(normalize))
            condition = boundary_condition(name, D)
            if condition:
                f.SetBoundaryCondition(condition)
            if valid:
                f.SetOutputRegionModeToValid()
            f.Update()
            want = f.GetOutput()
            got = check.run(operation, operation, paths, normalize=normalize, valid=valid, boundary=name)
            if not got:
                continue
            exact = arr(want)
            # A value halfway between integers may round either way.
            region = None
            if np.issubdtype(dtype, np.integer):
                region = np.abs(np.abs(exact - np.trunc(exact)) - 0.5) > 1e-6
            check.compare(operation, got[0], rounded(exact, dtype), tol=0 if region is not None else 1e-5,
                          relative=True, region=region, tag=(nd, dtype.__name__, size, name, normalize, valid))
            if valid:
                index = want.GetLargestPossibleRegion().GetIndex()
                origin = want.TransformIndexToPhysicalPoint(index)
                check.expect("valid origin", bool(np.allclose(got[0].GetOrigin(), origin, atol=1e-5)), (nd, size))

# Normalized correlation. Where either image is constant over the overlap the
# correlation is undefined: this gives zero, and ITK zero or rounding residue.
# Those positions are checked to be zero and left out of the comparison.
def defined(a, b, mask_a=None, mask_b=None):
    mask_a = np.ones(a.shape, bool) if mask_a is None else mask_a != 0
    mask_b = np.ones(b.shape, bool) if mask_b is None else mask_b != 0
    out = np.zeros([n + m - 1 for n, m in zip(a.shape, b.shape)], bool)
    for p in np.ndindex(out.shape):
        lag = [i - (m - 1) for i, m in zip(p, b.shape)]
        here = tuple(slice(max(l, 0), min(l + m, n)) for l, m, n in zip(lag, b.shape, a.shape))
        there = tuple(slice(max(-l, 0), min(n - l, m)) for l, m, n in zip(lag, b.shape, a.shape))
        both = mask_a[here] & mask_b[there]
        x, y = a[here][both], b[there][both]
        out[p] = x.size > 1 and np.ptp(x) > 0 and np.ptp(y) > 0
    return out


def correlate_check(name, got, want, region, tag):
    check.compare(name, got, want, tol=1e-6, region=region, tag=tag)
    check.expect(name + " undefined is zero", bool(np.all(arr(got)[~region] == 0)), tag)


for nd, dtype, trial in itertools.product((2, 3), TYPES, range(2)):
    F = image_type(itk.F, nd)
    D = image_type(itk.D, nd)
    fixed = check.image(dtype, SIZES[nd])
    fixed = like(fixed, arr(fixed), np.float64)
    size = [[7, 5], [6, 4]][trial] if nd == 2 else [[5, 4, 3], [6, 3, 4]][trial]
    moving = kernel_image(size, fixed, arr(check.image(dtype, size)).astype(np.float64))
    paths = [check.path(fixed), check.path(moving)]
    for overlap, fraction in ((0, 0.0), (6, 0.0), (0, 0.3)):
        f = itk.FFTNormalizedCorrelationImageFilter[D, D].New()
        f.SetFixedImage(fixed)
        f.SetMovingImage(moving)
        f.SetRequiredNumberOfOverlappingPixels(overlap)
        f.SetRequiredFractionOfOverlappingPixels(fraction)
        f.Update()
        got = check.run("correlation", "correlation", paths, overlap=overlap, fraction=fraction)
        if got:
            correlate_check("correlation", got[0], f.GetOutput(), defined(arr(fixed), arr(moving)),
                            (nd, dtype.__name__, overlap, fraction))
    masks = [kernel_image(s, fixed, (rng.random(s[::-1]) < 0.8).astype(np.float64) * (1 if trial == 0 else 255)) for s in (SIZES[nd], size)]
    mask_paths = [check.path(m) for m in masks]
    f = itk.MaskedFFTNormalizedCorrelationImageFilter[D, D].New()
    f.SetFixedImage(fixed)
    f.SetMovingImage(moving)
    f.SetFixedImageMask(masks[0])
    f.SetMovingImageMask(masks[1])
    f.SetRequiredNumberOfOverlappingPixels(3)
    f.Update()
    got = check.run("masked correlation", "correlation", paths + mask_paths, overlap=3)
    if got:
        correlate_check("masked correlation", got[0], f.GetOutput(),
                        defined(arr(fixed), arr(moving), arr(masks[0]), arr(masks[1])), (nd, dtype.__name__, trial))

# Deconvolution, on doubles and on integer images (rounded, as above).
for nd, dtype in itertools.product((2, 3), TYPES):
    img = check.image(dtype, SIZES[nd])
    double = like(img, arr(img), np.float64)
    path = check.path(img)
    for size in KERNELS[nd][:2]:
        kernel = kernel_image(size, double)
        paths = [path, check.path(kernel)]
        cases = [
            ("inverse", itk.InverseDeconvolutionImageFilter, {}, {}),
            ("inverse", itk.InverseDeconvolutionImageFilter, {"KernelZeroMagnitudeThreshold": 0.05}, {"threshold": 0.05}),
            ("tikhonov", itk.TikhonovDeconvolutionImageFilter, {"RegularizationConstant": 0.01},
             {"regularization": 0.01}),
            ("tikhonov", itk.TikhonovDeconvolutionImageFilter,
             {"RegularizationConstant": 0.01, "KernelZeroMagnitudeThreshold": 0.05},
             {"regularization": 0.01, "threshold": 0.05}),
            ("wiener", itk.WienerDeconvolutionImageFilter, {"NoiseVariance": 2.0}, {"noise_variance": 2.0}),
            ("wiener", itk.WienerDeconvolutionImageFilter, {"NoiseVariance": 0.0}, {"noise_variance": 0.0}),
            ("landweber", itk.LandweberDeconvolutionImageFilter, {"Alpha": 0.6, "NumberOfIterations": 5},
             {"alpha": 0.6, "iterations": 5}),
            ("projected-landweber", itk.ProjectedLandweberDeconvolutionImageFilter,
             {"Alpha": 0.6, "NumberOfIterations": 5}, {"alpha": 0.6, "iterations": 5}),
            ("richardson-lucy", itk.RichardsonLucyDeconvolutionImageFilter, {"NumberOfIterations": 6},
             {"iterations": 6}),
        ]
        for operation, cls, settings, options in cases:
            # Richardson-Lucy models counts. Negative integers this large make
            # it so ill-conditioned that ITK and a NumPy reference disagree by
            # parts in 1e5, so it gets counts; negative values are covered by
            # the floating point images.
            paths[0], double_in = path, double
            if operation == "richardson-lucy" and dtype == np.int16:
                counts = like(img, np.maximum(arr(img), 0))
                paths[0], double_in = check.path(counts), like(img, arr(counts), np.float64)
            f = cls.New(double_in)
            f.SetKernelImage(kernel)
            f.SetNormalize(True)
            for key, value in settings.items():
                getattr(f, "Set" + key)(value)
            f.Update()
            exact = arr(f.GetOutput())
            got = check.run(operation, operation, paths, normalize=1, **options)
            if not got:
                continue
            scale = max(np.abs(exact).max(), 1.0)
            if np.issubdtype(dtype, np.integer):
                # The tolerance for doubles below, and then the rounding.
                info = np.iinfo(dtype)
                check.compare(operation, got[0], np.clip(exact, info.min, info.max), tol=0.5 + 1e-5 * scale,
                              tag=(nd, dtype.__name__, size, settings))
            else:
                check.compare(operation, got[0], exact, tol=1e-5, relative=True,
                              tag=(nd, dtype.__name__, size, settings))

check.finish()
