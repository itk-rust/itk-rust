"""Compares the registration family of itk-rust with ITK.

usage: registration.py RUNNER WORKDIR
"""
import pathlib

import sys

import numpy as np
import itk

# `python -I` leaves the script's own directory off the path.
sys.path.append(str(pathlib.Path(__file__).resolve().parent))
from common import Check, TYPES  # noqa: E402

D = itk.D
check = Check(seed=7)
rng = check.rng


# ---------------------------------------------------------------- helpers

def text(values):
    return ",".join(repr(float(v)) for v in values)


def points_text(points):
    return ";".join(text(p) for p in points)


def run(name, operation, inputs, **options):
    """Runs the runner and returns {key: [arrays]} from its output lines."""
    result = check.run(name, operation, inputs, **options)
    if result is None:
        return None
    out = {}
    for line in result[1].splitlines():
        key, *values = line.split()
        out.setdefault(key, []).append(np.array([float(v) for v in values]))
    return out


def close(name, got, want, tol, detail=""):
    got, want = np.asarray(got, float), np.asarray(want, float)
    if got.shape != want.shape:
        check.expect(name, False, (detail, "shape", got.shape, want.shape))
        return
    scale = max(1.0, float(np.abs(want).max(initial=0.0)))
    worst = float(np.abs(got - want).max(initial=0.0)) / scale
    check.expect(name, worst <= tol, (detail, "relative error", worst, got.ravel()[:6], want.ravel()[:6]))


def values(array):
    return np.array([array[i] for i in range(array.Size())])


def itk_array(v):
    a = itk.Array[D](len(v))
    for i, x in enumerate(v):
        a[i] = float(x)
    return a


def parameters(v):
    p = itk.OptimizerParameters[D](len(v))
    for i, x in enumerate(v):
        p[i] = float(x)
    return p


def point(v):
    p = itk.Point[D, len(v)]()
    for i, x in enumerate(v):
        p[i] = float(x)
    return p


def tfm(transform, name):
    path = check.dir / f"{name}.tfm"
    itk.transformwrite([transform], str(path))
    return path


def jacobian_of(transform, x):
    j = itk.Array2D[D]()
    transform.ComputeJacobianWithRespectToParameters(point(x), j)
    return np.array([[j(r, c) for c in range(j.cols())] for r in range(j.rows())])


def rotation(nd):
    q, _ = np.linalg.qr(rng.normal(size=(nd, nd)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


# ---------------------------------------------------------------- transforms

def random_parameters(name, nd):
    """Parameters well away from the identity, in ITK's order."""
    angle = lambda n=1: rng.uniform(-0.8, 0.8, n)
    move = lambda: rng.uniform(-9, 9, nd)
    scale = lambda n: rng.uniform(0.7, 1.4, n)
    versor = lambda: rng.uniform(-0.4, 0.4, 3)
    matrix = lambda: (np.eye(nd) + rng.uniform(-0.3, 0.3, (nd, nd))).ravel()
    join = lambda *a: np.concatenate(a)
    return {
        "Identity": lambda: np.zeros(0),
        "Translation": move,
        "Scale": lambda: scale(nd),
        "ScaleLogarithmic": lambda: rng.uniform(-0.4, 0.4, nd),
        "Euler2D": lambda: join(angle(), move()),
        "CenteredRigid2D": lambda: join(angle(), move(), move()),
        "Similarity2D": lambda: join(scale(1), angle(), move()),
        "CenteredSimilarity2D": lambda: join(scale(1), angle(), move(), move()),
        "Euler3D": lambda: join(angle(3), move()),
        "CenteredEuler3D": lambda: join(angle(3), move(), move()),
        "Versor": versor,
        "VersorRigid3D": lambda: join(versor(), move()),
        "QuaternionRigid": lambda: join(versor(), [0.8], move()),
        "Similarity3D": lambda: join(versor(), move(), scale(1)),
        "ScaleVersor3D": lambda: join(versor(), move(), scale(3)),
        "ScaleSkewVersor3D": lambda: join(versor(), move(), scale(3), rng.uniform(-0.2, 0.2, 6)),
        "ComposeScaleSkewVersor3D": lambda: join(versor(), move(), scale(3), rng.uniform(-0.2, 0.2, 3)),
        "Affine": lambda: join(matrix(), move()),
        "CenteredAffine": lambda: join(matrix(), move(), move()),
    }[name]()


CENTERED = {"CenteredRigid2D", "CenteredSimilarity2D", "CenteredEuler3D", "CenteredAffine"}
ANY_DIMENSION = {"Identity", "Translation", "Scale", "ScaleLogarithmic", "Affine", "CenteredAffine"}
TWO = {"Euler2D", "CenteredRigid2D", "Similarity2D", "CenteredSimilarity2D"}


def make(name, nd):
    template = getattr(itk, name + "Transform")
    if name in ANY_DIMENSION:
        return template[D, nd].New()
    return template[D].New()


# The columns where ITK 5.4.8 departs from the true derivative:
# ScaleLogarithmic and CenteredAffine ignore the centre in the scale or matrix
# columns, CenteredEuler3D reports the identity for the centre parameters, and
# ComposeScaleSkewVersor3D is off in the versor columns.
WRONG_JACOBIAN = {
    "ScaleLogarithmic": lambda nd: range(nd),
    "CenteredAffine": lambda nd: range(nd * nd),
    "CenteredEuler3D": lambda nd: range(3, 6),
    "ComposeScaleSkewVersor3D": lambda nd: range(3),
}


def numeric(transform, x, p):
    columns = []
    for k in range(len(p)):
        h = 1e-6
        a = np.array(p, float)
        a[k] += h
        transform.SetParameters(parameters(a))
        high = np.array(list(transform.TransformPoint(point(x))))
        a[k] -= 2 * h
        transform.SetParameters(parameters(a))
        low = np.array(list(transform.TransformPoint(point(x))))
        columns.append((high - low) / (2 * h))
    transform.SetParameters(parameters(p))
    return np.array(columns).T


def spatial_numeric(transform, x):
    """d TransformPoint / dx by central differences, row-major."""
    columns = []
    for k in range(len(x)):
        high, low = np.array(x, float), np.array(x, float)
        high[k] += 1e-5
        low[k] -= 1e-5
        columns.append((np.array(list(transform.TransformPoint(point(high))))
                        - np.array(list(transform.TransformPoint(point(low))))) / 2e-5)
    return np.array(columns).T.ravel()


def versor_too_long():
    """A versor of length over one, which the optimizers can produce."""
    for name in ("VersorRigid3D", "Similarity3D", "ScaleVersor3D"):
        t = make(name, 3)
        p = values(t.GetParameters())
        p[:3] = [0.9, -0.8, 0.5]
        t.SetParameters(parameters(p))
        x = np.array([3.0, -4.0, 5.0])
        path = tfm(t, "long-" + name)
        # The file holds the versor as given; ITK normalizes it when it reads.
        back = itk.transformread(str(path))[0]
        out = run("long versor " + name, "transform", [path], points=points_text([x]))
        if out is not None:
            close("long versor " + name, out["point"][0], list(back.TransformPoint(point(x))), 1e-9)


def constructors_and_plain_reader():
    for nd in (2, 3):
        direction = rotation(nd)
        origin, dims = rng.uniform(-9, 9, nd), rng.uniform(20, 40, nd)
        mesh = [int(c) for c in rng.integers(1, 5, nd)]
        t = itk.BSplineTransform[D, nd, 3].New()
        d = t.GetTransformDomainPhysicalDimensions()
        m = t.GetTransformDomainMeshSize()
        for a in range(nd):
            d[a] = float(dims[a])
            m[a] = mesh[a]
        t.SetTransformDomainOrigin(point(origin))
        t.SetTransformDomainPhysicalDimensions(d)
        t.SetTransformDomainMeshSize(m)
        t.SetTransformDomainDirection(itk.matrix_from_array(direction))
        out = run("bspline constructor", "bspline", [], origin=text(origin), dimensions=text(dims),
                  mesh=",".join(map(str, mesh)), direction=text(direction.ravel()))
        if out is not None:
            close("bspline constructor", out["fixed"][0], values(t.GetFixedParameters()), 1e-12, nd)
    for name, nd in (("Affine", 2), ("Affine", 3), ("Similarity2D", 2), ("Similarity3D", 3),
                     ("ScaleSkewVersor3D", 3), ("ComposeScaleSkewVersor3D", 3),
                     ("CenteredEuler3D", 3), ("QuaternionRigid", 3)):
        t = make(name, nd)
        if name not in CENTERED:
            t.SetCenter(point(rng.uniform(-9, 9, nd)))
        t.SetParameters(parameters(random_parameters(name, nd)))
        x = rng.uniform(-20, 20, nd)
        out = run("plain reader " + name, "affine", [tfm(t, f"plain-{name}-{nd}")],
                  points=points_text([x]), dimension=nd)
        if out is not None:
            close("plain reader " + name, out["point"][0], list(t.TransformPoint(point(x))), 1e-9, nd)


def transforms():
    names = [
        "Identity", "Translation", "Scale", "ScaleLogarithmic", "Euler2D", "CenteredRigid2D",
        "Similarity2D", "CenteredSimilarity2D", "Euler3D", "CenteredEuler3D", "Versor",
        "VersorRigid3D", "QuaternionRigid", "Similarity3D", "ScaleVersor3D",
        "ScaleSkewVersor3D", "ComposeScaleSkewVersor3D", "Affine", "CenteredAffine",
    ]
    for name in names:
        dims = [2, 3] if name in ANY_DIMENSION else [2] if name in TWO else [3]
        for nd in dims:
            for trial in range(3):
                t = make(name, nd)
                if name not in CENTERED | {"Identity", "Translation"}:
                    t.SetCenter(point(rng.uniform(-20, 20, nd)))
                p = random_parameters(name, nd)
                if len(p):
                    t.SetParameters(parameters(p))
                if name == "Euler3D" and trial == 2:
                    t.SetComputeZYX(True)
                    t.SetParameters(parameters(p))
                tag = (name, nd, trial)
                xs = rng.uniform(-30, 30, (3, nd))
                options = {"points": points_text(xs)}
                if len(p):
                    update = rng.uniform(-0.05, 0.05, len(p))
                    options["update"] = text(update)
                    options["factor"] = 0.7
                out_path = check.dir / f"mine-{name}-{nd}-{trial}.tfm"
                out = run("transform " + name, "transform", [tfm(t, f"{name}-{nd}-{trial}")], tfm_out=out_path, **options)
                if out is None:
                    continue
                for k, x in enumerate(xs):
                    close("transform point " + name, out["point"][k], list(t.TransformPoint(point(x))), 1e-12, tag)
                    close("transform spatial jacobian " + name, out["spatial"][k],
                          spatial_numeric(t, x), 1e-6, tag)
                    if len(p):
                        want = jacobian_of(t, x)
                        got = out["jacobian"][k].reshape(want.shape)
                        if name not in WRONG_JACOBIAN:
                            close("transform jacobian " + name, got, want, 1e-9, tag)
                            continue
                        # ITK's Jacobian is not the derivative of its own
                        # TransformPoint in these columns. Ours is: check it
                        # against central differences of ITK's TransformPoint,
                        # and against ITK's Jacobian in the other columns.
                        close("transform derivative " + name, got, numeric(t, x, p), 1e-6, tag)
                        wrong = WRONG_JACOBIAN[name](nd)
                        right = [c for c in range(len(p)) if c not in wrong]
                        close("transform jacobian " + name, got[:, right], want[:, right], 1e-9, tag)
                # ITK reads what was written and agrees. ITK's factory does not
                # register every class, and then cannot read even its own file.
                try:
                    itk.transformread(str(check.dir / f"{name}-{nd}-{trial}.tfm"))
                except RuntimeError:
                    back = None
                else:
                    back = itk.transformread(str(out_path))[0]
                for x in xs if back is not None else []:
                    y = back.TransformPoint(point(x))
                    close("transform file " + name, list(y), list(t.TransformPoint(point(x))), 1e-9, tag)
                if len(p):
                    update_array = itk.Array[D](len(p))
                    for i, u in enumerate(update):
                        update_array[i] = float(u)
                    t.UpdateTransformParameters(update_array, 0.7)
                    close("transform update " + name, out["updated"][0], values(t.GetParameters()), 1e-9, tag)


def test_points(geometry_points, nd, count=12):
    return [rng.uniform(-40, 40, nd) for _ in range(count)] + list(geometry_points)


def bspline_transform(nd, direction):
    t = itk.BSplineTransform[D, nd, 3].New()
    dims = t.GetTransformDomainPhysicalDimensions()
    mesh = t.GetTransformDomainMeshSize()
    extent = rng.uniform(30, 60, nd)
    cells = [int(c) for c in rng.integers(2, 5, nd)]
    for a in range(nd):
        dims[a] = float(extent[a])
        mesh[a] = cells[a]
    origin = rng.uniform(-25, -5, nd)
    t.SetTransformDomainOrigin(point(origin))
    t.SetTransformDomainPhysicalDimensions(dims)
    t.SetTransformDomainMeshSize(mesh)
    t.SetTransformDomainDirection(itk.matrix_from_array(direction))
    inside = [origin + direction @ (rng.uniform(0, 1, nd) * extent) for _ in range(8)]
    # Next to the domain's corners, and just outside it. (On the edge itself,
    # the last bit of rounding decides.)
    inside += [origin + direction @ (extent * 1e-9), origin + direction @ (extent * (1 - 1e-9)),
               origin + direction @ (extent * 1.001), origin - direction @ (extent * 1e-3)]
    return t, inside


def vector_field(size, array):
    """An ITK image of double vectors; array is indexed [..., y, x, component]."""
    nd = len(size)
    field = itk.Image[itk.Vector[D, nd], nd].New()
    region = itk.ImageRegion[nd]()
    region.SetSize([int(s) for s in size])
    field.SetRegions(region)
    field.Allocate()
    for flat in np.ndindex(*array.shape[:-1]):
        vector = itk.Vector[D, nd]()
        for a in range(nd):
            vector[a] = float(array[flat][a])
        field.SetPixel([int(i) for i in flat[::-1]], vector)
    return field


def compare_points(name, t, out, xs, tol=1e-9, tag=""):
    for k, x in enumerate(xs):
        close(name, out["point"][k], list(t.TransformPoint(point(x))), tol, tag)


def deformable():
    for nd in (2, 3):
        for trial, direction in enumerate([np.eye(nd), rotation(nd)]):
            t, xs = bspline_transform(nd, direction)
            n = t.GetNumberOfParameters()
            p = rng.uniform(-3, 3, n)
            t.SetParametersByValue(parameters(p))
            update = rng.uniform(-0.1, 0.1, n)
            path = tfm(t, f"bspline-{nd}-{trial}")
            mine = check.dir / f"mine-bspline-{nd}-{trial}.tfm"
            out = run("bspline", "transform", [path], tfm_out=mine, points=points_text(xs), update=text(update))
            if out is None:
                continue
            compare_points("bspline point", t, out, xs, tag=(nd, trial))
            for k, x in enumerate(xs):
                close("bspline jacobian", out["jacobian"][k], jacobian_of(t, x).ravel(), 1e-9, (nd, trial))
            close("bspline update", out["updated"][0], p + update, 1e-12)
            back = itk.transformread(str(mine))[0]
            for x in xs:
                close("bspline file", list(back.TransformPoint(point(x))), list(t.TransformPoint(point(x))), 1e-9)

    for nd in (2, 3):
        field_type = itk.Image[itk.Vector[D, nd], nd]
        for trial in range(2):
            size = [9, 7, 6][:nd]
            field = vector_field(size, rng.uniform(-4, 4, size[::-1] + [nd]))
            field.SetSpacing([float(v) for v in rng.uniform(1, 4, nd)])
            field.SetOrigin([float(v) for v in rng.uniform(-10, 0, nd)])
            field.SetDirection(itk.matrix_from_array(rotation(nd) if trial else np.eye(nd)))
            t = itk.DisplacementFieldTransform[D, nd].New()
            t.SetDisplacementField(field)
            spacing, origin = np.array(field.GetSpacing()), np.array(field.GetOrigin())
            turn = itk.array_from_matrix(field.GetDirection())
            # Continuous indices inside, on the half-pixel border, and outside.
            indices = [rng.uniform(-0.45, np.array(size) - 0.55) for _ in range(8)]
            indices += [np.full(nd, -0.4), np.array(size) - 0.6, np.full(nd, -0.6), np.array(size) - 0.4]
            xs = [origin + turn @ (spacing * i) for i in indices]
            path = tfm(t, f"field-{nd}-{trial}")
            mine = check.dir / f"mine-field-{nd}-{trial}.tfm"
            update = rng.uniform(-0.5, 0.5, t.GetNumberOfParameters())
            out = run("field transform", "transform", [path], tfm_out=mine, points=points_text(xs),
                      update=text(update), factor=0.5)
            if out is None:
                continue
            compare_points("field transform point", t, out, xs, tag=(nd, trial))
            back = itk.transformread(str(mine))[0]
            for x in xs:
                close("field transform file", list(back.TransformPoint(point(x))), list(t.TransformPoint(point(x))), 1e-9)
            t.UpdateTransformParameters(itk_array(update), 0.5)
            close("field update", out["updated"][0], values(t.GetParameters()), 1e-9, (nd, trial))


def composite():
    for nd in (2, 3):
        first = make("Affine", nd)
        first.SetCenter(point(rng.uniform(-9, 9, nd)))
        first.SetParameters(parameters(random_parameters("Affine", nd)))
        name = "Euler2D" if nd == 2 else "VersorRigid3D"
        second = make(name, nd)
        second.SetCenter(point(rng.uniform(-9, 9, nd)))
        second.SetParameters(parameters(random_parameters(name, nd)))
        t = itk.CompositeTransform[D, nd].New()
        t.AddTransform(first)
        t.AddTransform(second)
        xs = [rng.uniform(-20, 20, nd) for _ in range(4)]
        mine = check.dir / f"mine-composite-{nd}.tfm"
        update = rng.uniform(-0.05, 0.05, t.GetNumberOfParameters())
        out = run("composite", "transform", [tfm(t, f"composite-{nd}")], tfm_out=mine, points=points_text(xs),
                  update=text(update), factor=0.6)
        if out is None:
            continue
        compare_points("composite point", t, out, xs, tag=nd)
        for k, x in enumerate(xs):
            close("composite jacobian", out["jacobian"][k], jacobian_of(t, x).ravel(), 1e-9, nd)
        back = itk.transformread(str(mine))[0]
        for x in xs:
            close("composite file", list(back.TransformPoint(point(x))), list(t.TransformPoint(point(x))), 1e-9)
        t.UpdateTransformParameters(itk_array(update), 0.6)
        close("composite update", out["updated"][0], values(t.GetParameters()), 1e-9, nd)


# ---------------------------------------------------------------- interpolators

def continuous(index):
    c = itk.ContinuousIndex[D, len(index)]()
    for i, v in enumerate(index):
        c[i] = float(v)
    return c


def sample_indices(size, rng, count=40):
    """Continuous indices all over the image, its half-pixel border included,
    and some pixel centres."""
    size = np.array(size)
    out = [rng.uniform(-0.49, size - 0.51) for _ in range(count)]
    out += [rng.integers(0, size).astype(float) for _ in range(6)]
    out += [np.full(len(size), -0.5), size - 1.0, np.zeros(len(size)), size - 0.51]
    return out


def compare_interpolator(name, image, function, tol, tag, **options):
    size = tuple(itk.size(image))
    indices = sample_indices(size, rng)
    out = run(name, "interpolate", [check.path(image)], indices=points_text(indices), **options)
    if out is None:
        return
    want = np.array([function.EvaluateAtContinuousIndex(continuous(i)) for i in indices])
    close(name, out["values"][0], want, tol, tag)


def interpolators():
    for nd, size in ((2, [13, 9]), (3, [9, 7, 6]), (2, [3, 2])):
        for dtype in TYPES:
            image = check.image(dtype, size)
            kind = type(image)
            tag = (nd, dtype.__name__, size)
            for name, make_function in (
                ("nearest", lambda: itk.NearestNeighborInterpolateImageFunction[kind, D].New()),
                ("linear", lambda: itk.LinearInterpolateImageFunction[kind, D].New()),
            ):
                f = make_function()
                f.SetInputImage(image)
                compare_interpolator(name, image, f, 1e-12, tag, interpolator=name)
            # ITK keeps B-spline coefficients in a type chosen by the third
            # template argument; ours are doubles, so compare with ITK on the
            # same values held as doubles. On an axis shorter than the spline's
            # support ITK's single reflection leaves the image, so such sizes
            # are not compared.
            double = itk.cast_image_filter(image, ttype=(kind, itk.Image[D, nd]))
            for order in range(6):
                if min(size) <= order:
                    continue
                f = itk.BSplineInterpolateImageFunction[itk.Image[D, nd], D, D].New()
                f.SetSplineOrder(order)
                f.SetInputImage(double)
                compare_interpolator("bspline", image, f, 1e-9, (*tag, order), interpolator="bspline", order=order)
            for sigma, alpha in ((1.0, 1.0), (0.8, 2.5)):
                f = itk.GaussianInterpolateImageFunction[kind, D].New()
                f.SetInputImage(image)
                array = itk.FixedArray[D, nd]()
                array.Fill(sigma)
                f.SetSigma(array)
                f.SetAlpha(alpha)
                # ITK integrates with vnl_erf, an approximation good to about
                # 1e-8; ours is good to machine precision.
                compare_interpolator("gaussian", image, f, 1e-7, (*tag, sigma, alpha),
                                     interpolator="gaussian", sigma=sigma, alpha=alpha)
            for window in ("Hamming", "Cosine", "Welch", "Lanczos"):
                for radius in (2, 3):
                    function = getattr(itk, window + "WindowFunction")[radius]
                    try:
                        f = itk.WindowedSincInterpolateImageFunction[kind, radius, function].New()
                    except (KeyError, itk.TemplateTypeError):
                        continue
                    f.SetInputImage(image)
                    compare_interpolator("sinc " + window, image, f, 1e-9, (*tag, radius),
                                         interpolator="sinc", window=window.lower(), radius=radius)


def label_gaussian():
    for nd, size in ((2, [13, 9]), (3, [9, 7, 6])):
        for dtype in (np.uint8, np.int16, np.uint16):
            array = rng.integers(0, 4, size[::-1]).astype(dtype)
            image = check.image(dtype, size, array=array)
            for sigma, alpha in ((1.0, 1.0), (0.7, 3.0)):
                f = itk.LabelImageGaussianInterpolateImageFunction[type(image), D].New()
                f.SetInputImage(image)
                s = itk.FixedArray[D, nd]()
                s.Fill(sigma)
                f.SetSigma(s)
                f.SetAlpha(alpha)
                compare_interpolator("label gaussian", image, f, 0.0, (nd, dtype.__name__, sigma, alpha),
                                     interpolator="labelgaussian", sigma=sigma, alpha=alpha)


# ---------------------------------------------------------------- metrics

def smooth_array(size, offset, invert=False):
    """Blobs with no symmetry, on index coordinates, plus a little noise."""
    nd = len(size)
    grid = np.indices(size[::-1]).astype(float)[::-1]  # x, y, z
    position = [(grid[a] - (size[a] - 1) / 2) / size[a] - offset[a] for a in range(nd)]

    def blob(center, width, height):
        return height * np.exp(-sum(((position[a] - center[a]) / width[a]) ** 2 for a in range(nd)))

    out = (blob([0.0, 0.0, 0.0], [0.3, 0.2, 0.25], 100)
           + blob([0.18, -0.15, 0.1], [0.1, 0.12, 0.2], 120)
           + blob([-0.16, 0.14, -0.1], [0.12, 0.2, 0.15], 70))
    if invert:
        out = 200 - out + 0.004 * out ** 2
    return out + rng.normal(0, 2, size[::-1])


def image_pair(nd, size, dtype, oblique, invert=False):
    """A fixed image and a moving one of the same scene on another grid."""
    direction = rotation(nd) if oblique else np.eye(nd)
    spacing = rng.uniform(0.7, 2.0, nd)
    origin = rng.uniform(-30, 30, nd)
    moving_spacing = spacing * rng.uniform(0.85, 1.15, nd)
    moving_size = [s + 3 for s in size]
    # Both grids are centred on nearly the same point.
    centre = origin + direction @ (spacing * (np.array(size) - 1) / 2)
    moving_origin = centre - direction @ (moving_spacing * (np.array(moving_size) - 1) / 2) + rng.uniform(-1, 1, nd)

    def convert(a):
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            a = np.clip(np.round(a), info.min, info.max)
        return a.astype(dtype)

    fixed = check.image(dtype, size, spacing, origin, direction,
                        array=convert(smooth_array(size, [0, 0, 0])))
    moving = check.image(dtype, moving_size, moving_spacing, moving_origin, direction,
                         array=convert(smooth_array(moving_size, [0.04, -0.03, 0.02], invert)))
    return fixed, moving, centre


def as_float(image, dtype=np.float32):
    nd = image.GetImageDimension()
    pixel = itk.F if dtype != np.float64 else itk.D
    return itk.cast_image_filter(image, ttype=(type(image), itk.Image[pixel, nd]))


def metric_transform(name, nd, centre):
    if name == "BSpline":
        t, _ = bspline_transform(nd, np.eye(nd))
        t.SetTransformDomainOrigin(point(centre - 25))
        dims = t.GetTransformDomainPhysicalDimensions()
        for a in range(nd):
            dims[a] = 50.0
        t.SetTransformDomainPhysicalDimensions(dims)
        t.SetParameters(parameters(rng.uniform(-1.5, 1.5, t.GetNumberOfParameters())))
        return t
    t = make(name, nd)
    if name != "Translation":
        t.SetCenter(point(centre))
    p = values(t.GetParameters())
    offsets = {
        "Translation": lambda: rng.uniform(-2, 2, nd),
        "Euler2D": lambda: np.r_[rng.uniform(-0.1, 0.1), rng.uniform(-2, 2, 2)],
        "Euler3D": lambda: np.r_[rng.uniform(-0.1, 0.1, 3), rng.uniform(-2, 2, 3)],
        "VersorRigid3D": lambda: np.r_[rng.uniform(-0.05, 0.05, 3), rng.uniform(-2, 2, 3)],
        "Similarity2D": lambda: np.r_[rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(-2, 2, 2)],
        "Similarity3D": lambda: np.r_[rng.uniform(-0.05, 0.05, 3), rng.uniform(-2, 2, 3), rng.uniform(-0.1, 0.1)],
        "Affine": lambda: np.r_[rng.uniform(-0.05, 0.05, nd * nd), rng.uniform(-2, 2, nd)],
    }[name]()
    t.SetParameters(parameters(p + offsets))
    return t


def itk_metric(kind, fixed, moving, transform, gradient_filter=False, fixed_mask=None,
               moving_mask=None, fixed_transform=None, **settings):
    image = type(fixed)
    metric = getattr(itk, kind + "ImageToImageMetricv4")[image, image].New()
    metric.SetFixedImage(fixed)
    metric.SetMovingImage(moving)
    metric.SetMovingTransform(transform)
    if fixed_transform is not None:
        metric.SetFixedTransform(fixed_transform)
    metric.SetUseMovingImageGradientFilter(gradient_filter)
    metric.SetUseFixedImageGradientFilter(False)
    metric.SetMaximumNumberOfWorkUnits(1)
    nd = fixed.GetImageDimension()
    for mask, setter in ((fixed_mask, metric.SetFixedImageMask), (moving_mask, metric.SetMovingImageMask)):
        if mask is not None:
            spatial = itk.ImageMaskSpatialObject[nd].New()
            spatial.SetImage(mask)
            spatial.Update()
            setter(spatial)
    for key, value in settings.items():
        getattr(metric, "Set" + key)(value)
    metric.Initialize()
    derivative = itk.Array[D](transform.GetNumberOfParameters())
    metric.GetDerivative(derivative)
    return metric.GetValue(), values(derivative), metric.GetNumberOfValidPoints()


METRICS = (
    ("meansquares", "MeanSquares", {}, {}, 1e-9),
    ("correlation", "Correlation", {}, {}, 1e-9),
    ("mattes", "MattesMutualInformation", {}, {}, 1e-9),
    ("mattes", "MattesMutualInformation", {"bins": 20}, {"NumberOfHistogramBins": 20}, 1e-9),
)


def compare_metric(tag, fixed, moving, transform, metrics=METRICS, dtype=np.float32, **kw):
    inputs = [check.path(fixed), check.path(moving), tfm(transform, f"metric-{check.files}")]
    itk_fixed, itk_moving = as_float(fixed, dtype), as_float(moving, dtype)
    for name, kind, options, settings, tol in metrics:
        options = dict(options)
        if kw.get("gradient_filter"):
            options["gradient_filter"] = 1
        for key in ("fixed_mask", "moving_mask"):
            if kw.get(key) is not None:
                options[key] = check.path(kw[key])
        if kw.get("fixed_transform") is not None:
            options["fixed_transform"] = tfm(kw["fixed_transform"], f"fixed-{check.files}")
        out = run(name, "metric", inputs, metric=name, **options)
        if out is None:
            continue
        value, derivative, valid = itk_metric(kind, itk_fixed, itk_moving, transform, **kw, **settings)
        label = name + (" gradient filter" if kw.get("gradient_filter") else "")
        close(label + " value", out["value"][0], [value], tol, tag)
        close(label + " derivative", out["derivative"][0], derivative, tol * 10, tag)
        check.expect(label + " valid points", out["valid"][0][0] == valid, (tag, out["valid"][0][0], valid))


def displacement_metric(nd, fixed, moving):
    """Mean squares against a displacement field over the fixed grid, whose
    derivative has a vector for every pixel."""
    size = [int(s) for s in itk.size(fixed)]
    field = vector_field(size, rng.uniform(-1, 1, size[::-1] + [nd]))
    field.SetSpacing(fixed.GetSpacing())
    field.SetOrigin(fixed.GetOrigin())
    field.SetDirection(fixed.GetDirection())
    t = itk.DisplacementFieldTransform[D, nd].New()
    t.SetDisplacementField(field)
    compare_metric((nd, "displacement field"), fixed, moving, t,
                   metrics=(("meansquares", "MeanSquares", {}, {}, 1e-9),))


def metrics():
    cases = {2: ([29, 23], ["Translation", "Euler2D", "Similarity2D", "Affine", "BSpline"]),
             3: ([17, 15, 13], ["Translation", "Euler3D", "VersorRigid3D", "Similarity3D", "Affine", "BSpline"])}
    for nd, (size, names) in cases.items():
        for trial, dtype in enumerate(TYPES):
            fixed, moving, centre = image_pair(nd, size, dtype, oblique=trial % 2 == 1, invert=trial >= 2)
            name = names[(trial + 1) % len(names)]
            compare_metric((nd, dtype.__name__, name), fixed, moving, metric_transform(name, nd, centre))
        fixed, moving, centre = image_pair(nd, size, np.float32, oblique=True)
        for name in names:
            compare_metric((nd, name), fixed, moving, metric_transform(name, nd, centre))
        t = metric_transform(names[1], nd, centre)
        # ITK's default moving gradient: recursive Gaussian derivatives. ITK
        # holds that gradient image in single precision, and the sums over it
        # agree to about that.
        filtered = tuple((n, k, o, s, 1e-8) for n, k, o, s, _ in METRICS)
        compare_metric((nd, "filter"), fixed, moving, t, metrics=filtered, gradient_filter=True)
        dfixed, dmoving, dcentre = image_pair(nd, size, np.float64, oblique=True)
        dt = metric_transform(names[1], nd, dcentre)
        compare_metric((nd, "filter double"), dfixed, dmoving, dt, dtype=np.float64,
                       metrics=filtered, gradient_filter=True)
        compare_metric((nd, "double"), dfixed, dmoving, dt, dtype=np.float64)
        compare_metric((nd, "neighborhood double"), dfixed, dmoving, dt, dtype=np.float64,
                       metrics=(("neighborhood", "ANTSNeighborhoodCorrelation", {}, {}, 1e-9),))
        masks = []
        for image in (fixed, moving):
            shape = itk.array_from_image(image).shape
            grid = np.indices(shape).astype(float)
            inside = sum(((grid[k] - shape[k] / 2) / (shape[k] * 0.4)) ** 2 for k in range(len(shape))) < 1
            mask = itk.image_from_array(inside.astype(np.uint8))
            mask.CopyInformation(image)
            masks.append(mask)
        compare_metric((nd, "fixed mask"), fixed, moving, t, fixed_mask=masks[0])
        compare_metric((nd, "moving mask"), fixed, moving, t, moving_mask=masks[1])
        shift = make("Translation", nd)
        shift.SetParameters(parameters(rng.uniform(-1.5, 1.5, nd)))
        compare_metric((nd, "fixed transform"), fixed, moving, t, fixed_transform=shift)
        displacement_metric(nd, fixed, moving)
        compare_metric((nd, "neighborhood"), fixed, moving, t,
                       metrics=(("neighborhood", "ANTSNeighborhoodCorrelation", {}, {}, 1e-9),))


# ---------------------------------------------------------------- optimizers

def itk_optimizer(name, metric, estimator=None, **settings):
    if name == "linesearch":
        optimizer = itk.GradientDescentLineSearchOptimizerv4Template[D].New()
    elif name == "conjugate":
        optimizer = itk.ConjugateGradientLineSearchOptimizerv4Template[D].New()
    else:
        optimizer = getattr(itk, {
            "gradient": "GradientDescentOptimizerv4",
            "regularstep": "RegularStepGradientDescentOptimizerv4",
        }[name]).New()
    optimizer.SetMetric(metric)
    if estimator is not None:
        scales = getattr(itk, "RegistrationParameterScalesFrom" + estimator)[type(metric)].New()
        scales.SetMetric(metric)
        optimizer.SetScalesEstimator(scales)
    for key, value in settings.items():
        getattr(optimizer, "Set" + key)(value)
    return optimizer


def optimizer_case(tag, kind, fixed, moving, transform_name, nd, centre):
    """The same optimizer on the same problem, here and in ITK."""
    names = {"meansquares": "MeanSquares", "correlation": "Correlation",
             "mattes": "MattesMutualInformation"}
    start = metric_transform(transform_name, nd, centre)
    path = tfm(start, f"opt-{check.files}")
    inputs = [check.path(fixed), check.path(moving), path]
    itk_fixed, itk_moving = as_float(fixed), as_float(moving)

    def build():
        t = itk.transformread(str(path))[0]
        t = itk.down_cast(t)
        metric = getattr(itk, names[kind] + "ImageToImageMetricv4")[type(itk_fixed), type(itk_fixed)].New()
        metric.SetFixedImage(itk_fixed)
        metric.SetMovingImage(itk_moving)
        metric.SetMovingTransform(t)
        metric.SetUseMovingImageGradientFilter(False)
        metric.SetUseFixedImageGradientFilter(False)
        metric.SetMaximumNumberOfWorkUnits(1)
        metric.Initialize()
        return t, metric

    runs = (
        ("gradient", "PhysicalShift", 1, {}),
        ("gradient", "PhysicalShift", 12, {}),
        ("gradient", "PhysicalShift", 60, {"window": 5, "minimum_convergence": 1e-4}),
        ("gradient", "Jacobian", 8, {}),
        ("gradient", "IndexShift", 8, {}),
        ("gradient", "PhysicalShift", 5, {"each": 1, "once": 0}),
        ("regularstep", "PhysicalShift", 1, {}),
        ("regularstep", "PhysicalShift", 40, {"learning_rate": 0.5}),
        # By the sixth step the line search can be choosing between values that
        # differ only by rounding.
        ("linesearch", "PhysicalShift", 5, {}),
        ("conjugate", "PhysicalShift", 4, {}),
    )
    for optimizer, estimator, iterations, extra in runs:
        label = f"optimizer {optimizer} {estimator}"
        out = run(label, "optimize", inputs, metric=kind, optimizer=optimizer,
                  estimator=estimator.lower(), iterations=iterations, print_scales=1, **extra)
        if out is None:
            continue
        t, metric = build()
        settings = {"NumberOfIterations": iterations}
        if "window" in extra:
            settings["ConvergenceWindowSize"] = extra["window"]
            settings["MinimumConvergenceValue"] = extra["minimum_convergence"]
        if "learning_rate" in extra:
            settings["LearningRate"] = extra["learning_rate"]
        if "each" in extra:
            settings["DoEstimateLearningRateOnce"] = False
            settings["DoEstimateLearningRateAtEachIteration"] = True
        opt = itk_optimizer(optimizer, metric, estimator, **settings)
        opt.StartOptimization()
        detail = (tag, transform_name, iterations)
        close(label + " scales", out["scales"][0], values(opt.GetScales()), 1e-9, detail)
        # Each step repeats the rounding of the last, so allow more than for
        # one metric evaluation.
        close(label + " position", out["position"][0], values(t.GetParameters()), 1e-6, detail)
        close(label + " value", out["value"][0], [opt.GetValue()], 1e-6, detail)
        check.expect(label + " iterations", out["iterations"][0][0] == opt.GetCurrentIteration(),
                     (detail, out["iterations"][0][0], opt.GetCurrentIteration()))


def optimizers():
    for nd, size, names in ((2, [29, 23], ["Translation", "Euler2D", "Affine"]),
                            (3, [17, 15, 13], ["Euler3D", "VersorRigid3D", "Similarity3D"])):
        for k, name in enumerate(names):
            fixed, moving, centre = image_pair(nd, size, np.float32, oblique=k == 1)
            kind = ["meansquares", "correlation", "mattes"][(k + nd) % 3]
            optimizer_case((nd, kind), kind, fixed, moving, name, nd, centre)


def search_optimizers():
    """These follow the published algorithms, not the libraries ITK wraps, so
    their steps differ. They must find the same minimum."""
    for nd, size in ((2, [41, 37]), (3, [21, 19, 17])):
        fixed, moving, centre = image_pair(nd, size, np.float32, oblique=nd == 3)
        start = make("Translation", nd)
        path = tfm(start, f"search-{nd}")
        t = make("Translation", nd)
        metric = itk.MeanSquaresImageToImageMetricv4[type(fixed), type(fixed)].New()
        metric.SetFixedImage(fixed)
        metric.SetMovingImage(moving)
        metric.SetMovingTransform(t)
        metric.SetUseMovingImageGradientFilter(False)
        metric.SetUseFixedImageGradientFilter(False)
        metric.SetMaximumNumberOfWorkUnits(1)
        metric.Initialize()
        opt = itk_optimizer("regularstep", metric, "PhysicalShift", NumberOfIterations=300,
                            MinimumStepLength=1e-6, GradientMagnitudeTolerance=1e-8)
        opt.StartOptimization()
        best, lowest = values(t.GetParameters()), metric.GetValue()
        for optimizer in ("lbfgs", "amoeba", "powell", "oneplusone"):
            out = run("optimizer " + optimizer, "optimize",
                      [check.path(fixed), check.path(moving), path], optimizer=optimizer, iterations=2000)
            if out is None:
                continue
            found, value = out["position"][0], out["value"][0][0]
            # Within a twentieth of a millimetre, or a lower value than ITK found.
            check.expect("optimizer " + optimizer + " minimum",
                         np.abs(found - best).max() < 0.05 or value < lowest,
                         (nd, found, best, value, lowest))


def exhaustive():
    fixed, moving, centre = image_pair(2, [25, 21], np.float32, oblique=True)
    t = metric_transform("Euler2D", 2, centre)
    path = tfm(t, "exhaustive")
    steps, length, scales = [2, 3, 1], 0.7, [0.05, 1.0, 1.5]
    out = run("exhaustive", "optimize", [check.path(fixed), check.path(moving), path],
              steps=",".join(map(str, steps)), step_length=length, scales=text(scales))
    if out is None:
        return
    metric = itk.MeanSquaresImageToImageMetricv4[type(fixed), type(fixed)].New()
    metric.SetFixedImage(fixed)
    metric.SetMovingImage(moving)
    metric.SetMovingTransform(t)
    metric.SetUseMovingImageGradientFilter(False)
    metric.SetUseFixedImageGradientFilter(False)
    metric.SetMaximumNumberOfWorkUnits(1)
    metric.Initialize()
    opt = itk.ExhaustiveOptimizerv4[D].New()
    opt.SetMetric(metric)
    opt.SetNumberOfSteps(steps)
    opt.SetStepLength(length)
    opt.SetScales(parameters(scales))
    opt.StartOptimization()
    close("exhaustive minimum", out["minimum"][0], [opt.GetMinimumMetricValue()], 1e-9)
    close("exhaustive maximum", out["maximum"][0], [opt.GetMaximumMetricValue()], 1e-9)
    close("exhaustive position", out["position"][0], values(opt.GetMinimumMetricValuePosition()), 1e-9)
    close("exhaustive maximum position", out["maximum-position"][0],
          values(opt.GetMaximumMetricValuePosition()), 1e-9)


# ---------------------------------------------------------------- registration

def itk_register(fixed, moving, transform, metric_name, optimizer_name, shrink, sigmas, settings):
    image = type(fixed)
    metric = getattr(itk, metric_name + "ImageToImageMetricv4")[image, image].New()
    metric.SetUseMovingImageGradientFilter(settings.get("gradient_filter", False))
    metric.SetUseFixedImageGradientFilter(False)
    metric.SetMaximumNumberOfWorkUnits(1)
    if metric_name == "MattesMutualInformation":
        metric.SetNumberOfHistogramBins(20)
    optimizer = itk_optimizer(optimizer_name, metric, "PhysicalShift", **settings.get("optimizer", {}))
    method = itk.ImageRegistrationMethodv4[image, image].New(FixedImage=fixed, MovingImage=moving)
    method.SetMetric(metric)
    method.SetOptimizer(optimizer)
    method.SetInitialTransform(transform)
    method.InPlaceOn()
    method.SetNumberOfLevels(len(shrink))
    method.SetShrinkFactorsPerLevel(shrink)
    method.SetSmoothingSigmasPerLevel([float(s) for s in sigmas])
    if "initial" in settings:
        method.SetMovingInitialTransform(settings["initial"])
    if "fixed_initial" in settings:
        method.SetFixedInitialTransform(settings["fixed_initial"])
    if "sampling" in settings:
        # MetricSamplingStrategyEnum: NONE, REGULAR, RANDOM.
        method.SetMetricSamplingStrategy({"regular": 1, "random": 2}[settings["sampling"]])
        method.SetMetricSamplingPercentage(0.5)
        method.MetricSamplingReinitializeSeed(121212)
    method.Update()
    return values(transform.GetParameters()), optimizer.GetValue()


def sampled_registration():
    """ITK jitters and draws its sample points differently, so only the place
    the registration arrives at can agree: to a quarter of a pixel."""
    for nd, size in ((2, [81, 73]), (3, [33, 31, 29])):
        fixed, moving, _ = image_pair(nd, size, np.float32, oblique=True)
        path = tfm(make("Translation", nd), f"sampled-{nd}")
        for sampling in ("regular", "random"):
            out = run("sampled registration", "register", [check.path(fixed), check.path(moving), path],
                      metric="meansquares", optimizer="regularstep", iterations=200, shrink="2,1",
                      sigmas="1,0", sampling=sampling, percentage=0.5)
            if out is None:
                continue
            t = make("Translation", nd)
            want, _ = itk_register(fixed, moving, t, "MeanSquares", "regularstep", [2, 1], [1, 0],
                                   {"sampling": sampling, "optimizer": {"NumberOfIterations": 200}})
            worst = float(np.abs(out["position"][0] - want).max())
            check.expect("sampled registration " + sampling, worst < 0.25 * min(fixed.GetSpacing()),
                         (nd, out["position"][0], want))


def registration():
    names = {"meansquares": "MeanSquares", "correlation": "Correlation",
             "mattes": "MattesMutualInformation"}
    cases = (
        (2, [41, 37], "Translation", "meansquares", "gradient", [1], [0], {}),
        (2, [41, 37], "Euler2D", "mattes", "regularstep", [2, 1], [1, 0], {}),
        (2, [41, 37], "Similarity2D", "correlation", "regularstep", [4, 2, 1], [2, 1, 0], {}),
        (3, [21, 19, 17], "Euler3D", "mattes", "gradient", [2, 1], [1.5, 0], {}),
        # Shrinking by three puts virtual points halfway between pixels, where
        # the last bit of a coordinate decides how ITK rounds the value to
        # float; ITK's own two ways of building that grid differ by 2e-8.
        (3, [21, 19, 17], "VersorRigid3D", "meansquares", "regularstep", [3, 1], [2, 0.5], {"tolerance": 1e-5}),
        # ITK holds the filtered gradient in single precision, and 15 steps
        # gather that rounding.
        (2, [41, 37], "Affine", "mattes", "regularstep", [2, 1], [1, 0],
         {"gradient_filter": True, "tolerance": 1e-5}),
        (2, [41, 37], "Translation", "meansquares", "regularstep", [2, 1], [1, 0], {"fixed_initial": True}),
        (2, [41, 37], "Translation", "mattes", "gradient", [2, 1], [1, 0], {"initial": True}),
    )
    for k, (nd, size, name, kind, optimizer, shrink, sigmas, options) in enumerate(cases):
        dtype = TYPES[k % len(TYPES)]
        fixed, moving, centre = image_pair(nd, size, dtype, oblique=k % 2 == 1, invert=kind == "mattes")
        start = make(name, nd)
        if name != "Translation":
            start.SetCenter(point(centre))
        path = tfm(start, f"register-{k}")
        extra = {}
        iterations = options.get("iterations", 15)
        tolerance = options.get("tolerance", 1e-6)
        settings = {"optimizer": {"NumberOfIterations": iterations}}
        if options.get("gradient_filter"):
            extra["gradient_filter"] = 1
            settings["gradient_filter"] = True
        if options.get("initial"):
            initial = make("Euler2D", nd)
            initial.SetCenter(point(centre))
            initial.SetParameters(parameters([0.05, 0.5, -0.5]))
            extra["initial"] = tfm(initial, f"register-initial-{k}")
            settings["initial"] = initial
        if options.get("fixed_initial"):
            shift = make("Translation", nd)
            shift.SetParameters(parameters([1.0, -0.5]))
            extra["fixed_initial"] = tfm(shift, f"register-fixed-{k}")
            settings["fixed_initial"] = shift
        out = run("register", "register", [check.path(fixed), check.path(moving), path], metric=kind,
                  bins=20, optimizer=optimizer, iterations=iterations, shrink=",".join(map(str, shrink)),
                  sigmas=text(sigmas), **extra)
        if out is None:
            continue
        t = itk.down_cast(itk.transformread(str(path))[0])
        want, value = itk_register(as_float(fixed), as_float(moving), t, names[kind], optimizer,
                                   shrink, sigmas, settings)
        tag = (nd, name, kind, optimizer, shrink, sigmas, dtype.__name__)
        close("registration parameters", out["position"][0], want, tolerance, tag)
        close("registration value", out["value"][0], [value], tolerance, tag)


transforms()
versor_too_long()
constructors_and_plain_reader()
deformable()
composite()
interpolators()
label_gaussian()
metrics()
optimizers()
search_optimizers()
exhaustive()
registration()
sampled_registration()
check.finish()
