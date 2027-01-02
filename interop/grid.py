"""Compares the `grid` filters of itk-rust with ITK.

usage: grid.py RUNNER WORKDIR, where RUNNER is the built `run_grid` example.
"""
import itertools
import pathlib
import sys

import numpy as np
import itk

# Found beside this script, also under `python -I`.
sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import Check, TYPES

c = Check(seed=7)
rng = c.rng

SIZES = [(13, 10), (9, 8, 7)]
FLOATS = (np.float32, np.float64)


def arr(image):
    return itk.array_from_image(image)


def rounded(a, dtype):
    """Rounds half away from zero and saturates, as itk-rust converts."""
    a = np.asarray(a, dtype=np.float64)
    if dtype in FLOATS:
        return a.astype(dtype)
    info = np.iinfo(dtype)
    return np.clip(np.sign(a) * np.floor(np.abs(a) + 0.5), info.min, info.max).astype(dtype)


def norm(image):
    """As read back from a file, which moves a start index into the origin."""
    return itk.imread(str(c.path(image)))


def double(image):
    out = itk.image_from_array(arr(image).astype(np.float64))
    out.CopyInformation(image)
    return out


def run(name, operation, images, **options):
    done = c.run(name, operation, [c.path(i) for i in images], **options)
    return None if done is None else done[0]


def same(name, operation, images, want, tol=0.0, relative=False, tag="", **options):
    got = run(name, operation, images, **options)
    if got is not None:
        c.compare(name, got, want, tol=tol, relative=relative, tag=tag)


def labels(dtype, size, values=(0, 1, 2, 5), direction=None):
    """A blocky label map with a few stray pixels."""
    shape = size[::-1]
    coarse = rng.choice(values, [s // 3 + 1 for s in shape])
    a = np.kron(coarse, np.ones([3] * len(shape), int))[tuple(slice(s) for s in shape)]
    stray = rng.random(shape) < 0.05
    a[stray] = rng.choice(values, int(stray.sum()))
    return c.image(dtype, size, array=a.astype(dtype), direction=direction)


def flips():
    for dtype, size in itertools.product(TYPES, SIZES):
        image = c.image(dtype, size)
        for axes in itertools.product([0, 1], repeat=len(size)):
            for about in [0, 1]:
                want = itk.flip_image_filter(
                    image, flip_axes=[bool(v) for v in axes], flip_about_origin=bool(about)
                )
                same("flip", "flip", [image], norm(want), axes=list(axes), about_origin=about, tag=(axes, about))


def permutations():
    for dtype, size in itertools.product(TYPES, SIZES):
        image = c.image(dtype, size)
        for order in itertools.permutations(range(len(size))):
            want = itk.permute_axes_image_filter(image, order=list(order))
            same("permute", "permute", [image], norm(want), order=list(order), tag=order)


def shifts_and_crops():
    for dtype, size in itertools.product(TYPES, SIZES):
        image = c.image(dtype, size)
        nd = len(size)
        for _ in range(4):
            shift = [int(v) for v in rng.integers(-25, 25, nd)]
            want = itk.cyclic_shift_image_filter(image, shift=shift)
            same("cyclic_shift", "cyclic_shift", [image], norm(want), shift=shift, tag=shift)

            lower = [int(v) for v in rng.integers(0, 3, nd)]
            upper = [int(v) for v in rng.integers(0, 3, nd)]
            want = itk.crop_image_filter(
                image, lower_boundary_crop_size=lower, upper_boundary_crop_size=upper
            )
            same("crop", "crop", [image], norm(want), lower=lower, upper=upper)

            extent = [s - l - u for s, l, u in zip(size, lower, upper)]
            region = itk.ImageRegion[nd]()
            region.SetIndex(lower)
            region.SetSize(extent)
            want = itk.region_of_interest_image_filter(image, region_of_interest=region)
            same("region_of_interest", "region_of_interest", [image], norm(want), start=lower, size=extent)


def shrinks():
    # Where the centres of the two grids leave a pixel half way between two
    # input pixels, itk-rust takes the higher. ITK rounds a physical round trip,
    # and rounding error takes either one. So: the pixels must agree where there
    # is no tie; on a tie ITK's must be one of the two neighbours and ours the
    # higher; and the grid must always agree.
    for dtype, size in itertools.product(TYPES, [(12, 11), (2, 7), (10, 9, 8)]):
        image = c.image(dtype, size)
        values = arr(image)
        for factors in itertools.product([1, 2, 3, 4], repeat=len(size)):
            if len(size) == 3 and rng.random() > 0.25:
                continue
            want = norm(itk.shrink_image_filter(image, shrink_factors=list(factors)))
            got = run("shrink", "shrink", [image], factors=list(factors))
            if got is None:
                continue
            count = [max(n // f, 1) for n, f in zip(size, factors)]
            step = [f if m > 1 else 0 for m, f in zip(count, factors)]
            spare = [n - (m - 1) * s for n, m, s in zip(size, count, step)]
            upper = [v // 2 for v in spare]
            choices = [[u, u - 1] if v % 2 == 0 else [u] for u, v in zip(upper, spare)]

            def taken(first):
                along = [[o + i * s for i in range(m)] for o, m, s in zip(first, count, step)]
                return values[np.ix_(*along[::-1])]

            tag = (size, factors)
            c.expect("shrink ITK takes a neighbour",
                     any(np.array_equal(arr(want), taken(first)) for first in itertools.product(*choices)), tag)
            c.compare("shrink", got, taken(upper), tag=tag)
            same_geometry("shrink grid", got, want, tag)
            if all(len(choice) == 1 for choice in choices):
                c.compare("shrink untied", got, want, tag=tag)


def same_geometry(name, got, want, tag):
    ok = tuple(itk.size(got)) == tuple(itk.size(want))
    for a, b in ((got.GetSpacing(), want.GetSpacing()), (got.GetOrigin(), want.GetOrigin())):
        ok = ok and np.allclose(np.array(a), np.array(b), atol=1e-5)
    ok = ok and np.allclose(
        itk.array_from_matrix(got.GetDirection()), itk.array_from_matrix(want.GetDirection()), atol=1e-5
    )
    c.expect(name, ok, (tag, tuple(got.GetOrigin()), tuple(want.GetOrigin())))


def bin_shrinks():
    for dtype, size in itertools.product(TYPES, SIZES):
        image = c.image(dtype, size)
        for factors in [[2] * len(size), [3, 2, 1][: len(size)]]:
            want = norm(itk.bin_shrink_image_filter(image, shrink_factors=factors))
            same("bin_shrink", "bin_shrink", [image], want, factors=factors, tag=factors)


def expands():
    for dtype, size in itertools.product(TYPES, [(7, 5), (5, 4, 3)]):
        image = c.image(dtype, size)
        nd = len(size)
        for factors in [[2] * nd, [3, 1, 4][:nd], [4, 3, 2][:nd]]:
            # Computed in double, then rounded where itk-rust rounds. With
            # whole factors the exact value of an integer image is a multiple
            # of 1 / prod(2 f); ITK's double is within rounding of it.
            exact = norm(itk.expand_image_filter(double(image), expand_factors=factors))
            values = arr(exact)
            if dtype not in FLOATS:
                d = np.prod([2 * f for f in factors])
                c.expect("expand exact", np.abs(values * d - np.round(values * d)).max() < 1e-6, factors)
                values = np.round(values * d) / d
            want = itk.image_from_array(rounded(values, dtype))
            want.CopyInformation(exact)
            if dtype != np.float32:
                same("expand", "expand", [image], want, factors=factors, tag=factors)
            else:
                # A float32 result half way between two floats rounds either
                # way, as ITK's index through physical space falls. So ours
                # must be a nearest float32 to ITK's double.
                got = run("expand", "expand", [image], factors=factors)
                if got is not None:
                    limit = 0.5 * np.spacing(np.abs(values).astype(np.float32)) + 1e-9 * np.abs(values)
                    c.expect("expand float", bool(np.all(np.abs(arr(got) - values) <= limit)), factors)
                    c.compare("expand geometry", got, want, tol=1e-6, relative=True)
            kind = itk.NearestNeighborInterpolateImageFunction[type(image), itk.D].New()
            want = norm(itk.expand_image_filter(image, expand_factors=factors, interpolator=kind))
            same("expand nearest", "expand", [image], want, factors=factors, nearest=1, tag=factors)


def information():
    for dtype, size in itertools.product(TYPES, SIZES):
        image = c.image(dtype, size)
        nd = len(size)
        spacing = [float(v) for v in rng.uniform(0.3, 2, nd)]
        origin = [float(v) for v in rng.uniform(-9, 9, nd)]
        direction, _ = np.linalg.qr(rng.normal(size=(nd, nd)))
        for center in [0, 1]:
            want = itk.change_information_image_filter(
                image,
                output_spacing=spacing,
                output_origin=origin,
                output_direction=itk.matrix_from_array(direction),
                change_spacing=True,
                change_origin=True,
                change_direction=True,
                center_image=bool(center),
            )
            same(
                "change_information", "change_information", [image], norm(want),
                spacing=spacing, origin=origin, direction=[float(v) for v in direction.ravel()],
                center=center,
            )
        want = itk.change_information_image_filter(image, center_image=True)
        same("center_image", "change_information", [image], norm(want), center=1)


def orients():
    codes = []
    for order in itertools.permutations(["RL", "AP", "IS"]):
        codes += ["".join(p) for p in itertools.product(*order)]
    flags = itk.SpatialOrientationEnums
    for trial in range(40):
        dtype = TYPES[trial % len(TYPES)]
        image = c.image(dtype, (5, 4, 3))
        for code in [codes[trial % len(codes)], "RAI"]:
            f = itk.OrientImageFilter[type(image), type(image)].New(image)
            f.UseImageDirectionOn()
            f.SetDesiredCoordinateOrientation(
                getattr(flags, "ValidCoordinateOrientations_ITK_COORDINATE_ORIENTATION_" + code)
            )
            f.Update()
            same("orient", "orient", [image], norm(f.GetOutput()), orientation=code, tag=(trial, code))


def pads():
    for dtype, size in itertools.product(TYPES, [(5, 4), (4, 3, 2)]):
        image = c.image(dtype, size)
        nd = len(size)
        for _ in range(3):
            lower = [int(v) for v in rng.integers(0, 14, nd)]
            upper = [int(v) for v in rng.integers(0, 14, nd)]
            bounds = dict(pad_lower_bound=lower, pad_upper_bound=upper)
            options = dict(lower=lower, upper=upper, tag=(size, lower, upper))
            for name in ["wrap_pad", "zero_flux_neumann_pad", "mirror_pad"]:
                want = getattr(itk, name + "_image_filter")(image, **bounds)
                same(name, name, [image], norm(want), **options)
            want = itk.constant_pad_image_filter(image, constant=7, **bounds)
            same("constant_pad", "constant_pad", [image], norm(want), value=7, **options)
            for base in [0.5, 0.7]:
                exact = norm(itk.mirror_pad_image_filter(double(image), decay_base=base, **bounds))
                want = itk.image_from_array(rounded(arr(exact), dtype))
                want.CopyInformation(exact)
                same("mirror_pad decay", "mirror_pad", [image], want, decay=base, **options)


def tiles():
    def check(images, layout, tag):
        nd = len(layout)
        I = type(images[0])
        pixel = itk.template(images[0])[1][0]
        f = itk.TileImageFilter[I, itk.Image[pixel, nd]].New()
        f.SetLayout(layout)
        f.SetDefaultPixelValue(3)
        for k, image in enumerate(images):
            f.SetInput(k, image)
        f.UpdateLargestPossibleRegion()
        same("tile", "tile", images, norm(f.GetOutput()), layout=layout, default=3, tag=tag)

    for dtype in TYPES:
        # ITK wants every input to claim the same physical space or not; only
        # the first one's spacing and origin reach the output.
        spacing, origin = [0.7, 1.9], [3.0, -4.0]
        direction, _ = np.linalg.qr(rng.normal(size=(2, 2)))
        flat = [
            c.image(dtype, tuple(int(v) for v in rng.integers(1, 6, 2)), spacing, origin, direction)
            for _ in range(5)
        ]
        for layout in [[2, 0], [3, 2], [5, 1], [1, 0], [2, 4]]:
            check(flat, layout, layout)
        check(flat[:2], [3, 2], "empty cells")
        for layout in [[2, 2, 0], [1, 1, 0], [2, 3, 1]]:
            check(flat, layout, layout)
        direction, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        solid = [
            c.image(dtype, tuple(int(v) for v in rng.integers(1, 5, 3)), [1, 2, 3], [4, 5, 6], direction)
            for _ in range(5)
        ]
        for layout in [[2, 2, 0], [1, 1, 0], [3, 1, 2]]:
            check(solid, layout, layout)


def joins():
    for dtype, size in itertools.product(TYPES, [(6, 5), (5, 4, 3)]):
        first = c.image(dtype, size)
        images = [first]
        for _ in range(2):
            image = c.image(dtype, size)
            image.CopyInformation(first)
            images.append(image)
        want = norm(itk.join_series_image_filter(*images, spacing=2.5, origin=-7.0))
        same("join_series", "join_series", images, want, spacing=2.5, origin=-7.0)

        f = itk.ComposeImageFilter[type(first), itk.VectorImage[itk.template(first)[1][0], len(size)]].New()
        for k, image in enumerate(images):
            f.SetInput(k, image)
        f.Update()
        # The same buffer; itk-rust makes the component an axis.
        got = run("interleave", "interleave", images)
        if got is not None:
            c.compare("interleave", got, arr(f.GetOutput()))


def interpolations():
    for dtype, size in itertools.product(TYPES, SIZES):
        a = c.image(dtype, size)
        b = c.image(dtype, size)
        b.CopyInformation(a)
        for distance in [0.0, 0.25, 0.77, 1.0]:
            f = itk.InterpolateImageFilter[itk.Image[itk.D, len(size)], itk.Image[itk.D, len(size)]].New()
            f.SetInput1(double(a))
            f.SetInput2(double(b))
            f.SetDistance(distance)
            f.Update()
            want = itk.image_from_array(rounded(arr(f.GetOutput()), dtype))
            want.CopyInformation(a)
            same("interpolate", "interpolate", [a, b], want, distance=distance, tag=distance)


def pastes():
    for dtype, size in itertools.product(TYPES, SIZES):
        nd = len(size)
        destination = c.image(dtype, size)
        source = c.image(dtype, tuple(s - 2 for s in size))
        for trial in range(8):
            extent = [int(rng.integers(1, s - 1)) for s in size]
            start = [int(rng.integers(0, s - 2 - e + 1)) for s, e in zip(size, extent)]
            index = [int(rng.integers(-4, s + 2)) for s in size]
            region = itk.ImageRegion[nd]()
            region.SetIndex(start)
            region.SetSize(extent)
            want = itk.paste_image_filter(
                destination, source_image=source, source_region=region, destination_index=index
            )
            same(
                "paste", "paste", [destination, source], norm(want),
                start=start, size=extent, index=index, tag=(extent, start, index),
            )
            corner = itk.ImageRegion[nd]()
            corner.SetSize(extent)
            want = itk.paste_image_filter(
                destination, constant=9, source_region=corner, destination_index=index
            )
            same(
                "paste_constant", "paste_constant", [destination], norm(want),
                value=9, size=extent, index=index, tag=(extent, index),
            )
    # A 2D source in a 3D image. Python wraps only equal dimensions, so ITK is
    # given the same pixels as a source one slice thick.
    for dtype in TYPES:
        destination = c.image(dtype, (9, 8, 7))
        flat = c.image(dtype, (5, 4))
        for skipped in range(3):
            shape = [5, 4]
            shape.insert(skipped, 1)
            thick = c.image(dtype, tuple(shape), array=arr(flat).reshape(shape[::-1]))
            region = itk.ImageRegion[3]()
            region.SetSize(shape)
            index = [2, 3, 4]
            want = itk.paste_image_filter(
                destination, source_image=thick, source_region=region, destination_index=index
            )
            same(
                "paste skip_axes", "paste", [destination, flat], norm(want),
                start=[0, 0], size=[5, 4], index=index, skip=[int(a == skipped) for a in range(3)],
                tag=skipped,
            )


def slices():
    for dtype in TYPES:
        image = c.image(dtype, (9, 8, 7))
        I = type(image)
        Flat = itk.Image[itk.template(image)[1][0], 2]
        for axis in range(3):
            inner = itk.MedianImageFilter[Flat, Flat].New()
            inner.SetRadius(1)
            f = itk.SliceBySliceImageFilter[I, I].New()
            f.SetInput(image)
            f.SetFilter(inner)
            f.SetDimension(axis)
            f.Update()
            same("slice_by_slice", "slice_by_slice", [image], norm(f.GetOutput()), axis=axis, radius=1, tag=axis)


def warps():
    for dtype, size in itertools.product(TYPES, SIZES):
        nd = len(size)
        image = c.image(dtype, size)
        grid = c.image(np.float32, size, spacing=np.array(image.GetSpacing()) * 0.9,
                       origin=np.array(image.GetOrigin()) + 0.3,
                       direction=itk.array_from_matrix(image.GetDirection()))
        field = rng.normal(0, 2.0, size[::-1] + (nd,)).astype(np.float32)
        components = []
        for k in range(nd):
            part = itk.image_from_array(np.ascontiguousarray(field[..., k]))
            part.CopyInformation(grid)
            components.append(part)
        Field = itk.Image[itk.Vector[itk.F, nd], nd]
        vectors = itk.image_view_from_array(np.ascontiguousarray(field), ttype=Field)
        vectors.CopyInformation(grid)
        Double = itk.Image[itk.D, nd]
        for nearest in [0, 1]:
            f = itk.WarpImageFilter[Double, Double, Field].New()
            f.SetInput(double(image))
            f.SetDisplacementField(vectors)
            f.SetOutputParametersFromImage(grid)
            f.SetEdgePaddingValue(5)
            if nearest:
                f.SetInterpolator(itk.NearestNeighborInterpolateImageFunction[Double, itk.D].New())
            f.Update()
            exact = norm(f.GetOutput())
            want = itk.image_from_array(rounded(arr(exact), dtype))
            want.CopyInformation(exact)
            tol = 1e-5 if dtype == np.float32 else 0
            same("warp", "warp", [image, *components], want, tol=tol, relative=True,
                 padding=5, nearest=nearest, tag=nearest)


def source(name, dtype, grid, **settings):
    """An ITK source on the grid of `grid`, in double, rounded to dtype."""
    nd = grid.GetImageDimension()
    s = getattr(itk, name)[itk.Image[itk.D, nd]].New()
    s.SetSize(itk.size(grid))
    s.SetSpacing(grid.GetSpacing())
    s.SetOrigin(grid.GetOrigin())
    s.SetDirection(grid.GetDirection())
    for key, value in settings.items():
        getattr(s, "Set" + key)(value)
    s.Update()
    out = itk.image_from_array(rounded(arr(s.GetOutput()), dtype))
    out.CopyInformation(grid)
    return out


def sources():
    for dtype, size, trial in itertools.product(TYPES, [(17, 14), (11, 9, 8)], range(3)):
        nd = len(size)
        direction = None if trial else np.eye(nd)
        grid = c.image(dtype, size, direction=direction)
        centre = arr_center(grid)
        sigma = [float(v) for v in rng.uniform(2, 9, nd)]
        mean = [float(v) for v in centre + rng.uniform(-4, 4, nd)]
        tol = 1e-6 if dtype == np.float32 else 0
        for normalized in [0, 1]:
            scale = 5000.0 if normalized else 200.0
            want = source("GaussianImageSource", dtype, grid, Sigma=sigma, Mean=mean,
                          Scale=scale, Normalized=bool(normalized))
            same("gaussian_source", "gaussian_source", [grid], want, tol=tol, relative=True,
                 sigma=sigma, mean=mean, scale=scale, normalized=normalized)
        # A Gabor kernel lies in -1..1, which rounds away in integers.
        if dtype == np.float32:
            for imaginary in [0, 1]:
                want = source("GaborImageSource", dtype, grid, Sigma=sigma, Mean=mean,
                              Frequency=0.13, CalculateImaginaryPart=bool(imaginary))
                same("gabor_source", "gabor_source", [grid], want, tol=1e-6,
                     sigma=sigma, mean=mean, frequency=0.13, imaginary=imaginary)

        width = [float(v) for v in rng.uniform(0.5, 3, nd)]
        gap = [float(v) for v in rng.uniform(3, 9, nd)]
        offset = [float(v) for v in rng.uniform(-4, 12, nd)]
        which = [int(v) for v in rng.integers(0, 2, nd)] if trial == 2 else [1] * nd
        # ITK's grid follows the direction's diagonal only, so keep it positive
        # here; a negative one is compared below.
        d = itk.array_from_matrix(grid.GetDirection())
        d = d * np.where(np.diag(d) < 0, -1.0, 1.0)
        for turned in [d, -np.eye(nd)] if trial else [d]:
            shaped = c.image(dtype, size, spacing=grid.GetSpacing(), origin=grid.GetOrigin(),
                             direction=turned)
            want = source("GridImageSource", dtype, shaped, Sigma=width, GridSpacing=gap,
                          GridOffset=offset, Scale=200.0,
                          WhichDimensions=[bool(v) for v in which])
            if not np.isfinite(arr(want).astype(float)).all():
                continue
            same("grid_source", "grid_source", [shaped], want, tol=1e-6 if dtype == np.float32 else 0,
                 relative=True, sigma=width, grid_spacing=gap, grid_offset=offset, scale=200.0,
                 which=which, tag=(trial, which))

    for size in SIZES:
        nd = len(size)
        grid = c.image(np.float32, size)
        f = itk.PhysicalPointImageSource[itk.Image[itk.Vector[itk.F, nd], nd]].New()
        f.SetSize(itk.size(grid))
        f.SetSpacing(grid.GetSpacing())
        f.SetOrigin(grid.GetOrigin())
        f.SetDirection(grid.GetDirection())
        f.Update()
        points = arr(f.GetOutput())
        for k in range(nd):
            want = itk.image_from_array(np.ascontiguousarray(points[..., k]))
            want.CopyInformation(grid)
            same("physical_point_source", "physical_point_source", [grid], want, tol=1e-6,
                 relative=True, component=k)


def arr_center(image):
    index = (np.array(itk.size(image)) - 1) / 2
    d = itk.array_from_matrix(image.GetDirection())
    return np.array(image.GetOrigin()) + d @ (np.array(image.GetSpacing()) * index)


def contours():
    for dtype, size in itertools.product(TYPES, [(14, 11), (10, 9, 8), (7, 6, 5, 4)]):
        image = labels(dtype, size)
        for full in [0, 1]:
            want = itk.binary_contour_image_filter(
                image, foreground_value=1, background_value=7, fully_connected=bool(full)
            )
            same("binary_contour", "binary_contour", [image], want,
                 foreground=1, background=7, full=full, tag=(len(size), full))
            for background in [0, 2]:
                want = itk.label_contour_image_filter(
                    image, background_value=background, fully_connected=bool(full)
                )
                same("label_contour", "label_contour", [image], want,
                     background=background, full=full, tag=(len(size), full))
        if dtype not in FLOATS:
            want = itk.change_label_image_filter(image, change_map={1: 2, 2: 1, 5: 9})
            same("change_label", "change_label", [image], want, changes=[1, 2, 2, 1, 5, 9])


def traced(image, value, reverse, connect):
    f = itk.ContourExtractor2DImageFilter[type(image)].New(image)
    f.SetContourValue(value)
    f.SetReverseContourOrientation(reverse)
    f.SetVertexConnectHighPixels(connect)
    f.Update()
    out = []
    for i in range(f.GetNumberOfIndexedOutputs()):
        vertices = f.GetOutput(i).GetVertexList()
        points = [vertices.GetElement(j) for j in range(vertices.Size())]
        if points:
            out.append([(float(p[0]), float(p[1])) for p in points])
    return out


def isocontours():
    """The same contours, in the same order, from the same first vertex."""

    def check(image, value, tag):
        for reverse, connect in itertools.product([0, 1], [0, 1]):
            done = c.run("contours", "contours", [c.path(image)], value=value, reverse=reverse,
                         connect_high=connect)
            if done is None:
                continue
            ours = [[tuple(map(float, w.split(","))) for w in line.split()] for line in done[1].splitlines()]
            theirs = traced(image, value, bool(reverse), bool(connect))
            ok = [len(p) for p in ours] == [len(p) for p in theirs] and all(
                np.allclose(p, q, atol=1e-9) for p, q in zip(ours, theirs)
            )
            c.expect("contours", ok, (tag, reverse, connect, ours[:2], theirs[:2]))

    for dtype in TYPES:
        for trial in range(6):
            size = tuple(int(v) for v in rng.integers(2, 12, 2))
            # Integers with a value between them, so no crossing is at a pixel.
            a = rng.integers(0, 4 if trial % 2 else 2, size[::-1]).astype(dtype)
            check(c.image(dtype, size, array=a), 1.5 if trial % 2 else 0.5, (size, trial))
        image = c.image(dtype, (14, 11))
        values = arr(image)
        check(image, float(np.median(values)) + 0.25, "noise")
    # Values equal to the contour value, where contours end at pixel centres
    # and meet there. Chosen cases: on some such inputs ITK 5.4.8's Python
    # module crashes.
    for rows, value in [
        ([[0, 5, 10], [0, 5, 10]], 5),
        ([[0, 0, 0], [0, 10, 0], [0, 0, 0]], 0),
        ([[1, 1, 3, 3, 1], [0, 3, 0, 1, 2]], 1),
    ]:
        a = np.array(rows, np.float32)
        check(c.image(np.float32, a.shape[::-1], array=a), value, rows)


def colors():
    for dtype, size in itertools.product([np.uint8, np.int16, np.uint16], SIZES):
        image = labels(dtype, size, values=(0, 1, 2, 29, 30, 31, 77, 200))
        nd = len(size)
        RGB = itk.Image[itk.RGBPixel[itk.UC], nd]
        for background in [0, 2]:
            f = itk.LabelToRGBImageFilter[type(image), RGB].New(image)
            f.SetBackgroundValue(background)
            f.Update()
            for k in range(3):
                want = itk.image_from_array(np.ascontiguousarray(arr(f.GetOutput())[..., k]))
                want.CopyInformation(image)
                same("label_to_rgb", "label_to_rgb", [image], want, background=background, component=k)

        grey = c.image(np.uint8, size)
        grey.CopyInformation(image)
        g = arr(grey).astype(np.float64)

        def overlay(opacity):
            f = itk.LabelOverlayImageFilter[type(grey), type(image), RGB].New()
            f.SetInput(grey)
            f.SetLabelImage(image)
            f.SetOpacity(opacity)
            f.Update()
            return arr(f.GetOutput()).astype(np.float64)

        colour = overlay(1.0)
        for opacity in [0.0, 0.3, 0.5, 1.0]:
            theirs = overlay(opacity)
            for k in range(3):
                exact = np.where(arr(image) == 0, g, (1 - opacity) * g + opacity * colour[..., k])
                # ITK truncates the blend and itk-rust rounds it: check both
                # against the same exact value. Where the blend is a whole
                # number, ITK's arithmetic can fall just short and lose 1.
                c.expect("label_overlay truncation in ITK",
                         np.all((theirs[..., k] == np.floor(exact + 1e-9))
                                | (theirs[..., k] == np.floor(exact - 1e-9))), opacity)
                got = run("label_overlay", "label_overlay", [grey, image], opacity=opacity, component=k)
                if got is not None:
                    c.compare("label_overlay", got, rounded(exact, np.uint8), tag=(opacity, k))


for part in [
    flips, permutations, shifts_and_crops, shrinks, bin_shrinks, expands, information, orients,
    pads, tiles, joins, interpolations, pastes, slices, warps, sources, contours, isocontours,
    colors,
]:
    part()
    print(part.__name__, c.total, sum(map(len, c.failures.values())), flush=True)
c.finish()
