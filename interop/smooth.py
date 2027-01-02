"""Compares the smoothing and feature filters of itk-rust with ITK.

    python interop/smooth.py target/release/examples/run_smooth WORKDIR

Where the two deliberately differ, the script checks what does agree and says
why. All data is synthetic.
"""
import itertools
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
import itk

from common import Check, TYPES

itk.ProcessObject.SetGlobalWarningDisplay(False)

check = Check(seed=7)
SIZES = {2: (23, 19), 3: (13, 11, 9)}
# Single precision, as both compute; relative to the largest value.
TOL = 1e-5


def floating(image):
    """The same image with float pixels, as the reference input."""
    out = itk.image_from_array(itk.array_from_image(image).astype(np.float32))
    out.CopyInformation(image)
    return out


def array(image):
    return itk.array_from_image(image)


def types_of(dim):
    return itk.Image[itk.F, dim]


def reference(name, image, **settings):
    """Runs an ITK filter from float to float."""
    F = types_of(image.GetImageDimension())
    f = getattr(itk, name)[F, F].New(image)
    for key, value in settings.items():
        getattr(f, "Set" + key)(value)
    f.Update()
    return f.GetOutput()


def ours(name, operation, image, **options):
    done = check.run(name, operation, [check.path(image)], **options)
    return None if done is None else done[0]


def agree(name, got, want, tol=TOL, relative=True, **rest):
    if got is not None:
        check.compare(name, got, want, tol=tol, relative=relative, **rest)


def cases():
    """Every pixel type in 2D and 3D, with random spacing and direction."""
    for dim in (2, 3):
        for dtype in TYPES:
            image = check.image(dtype, SIZES[dim])
            yield dim, dtype, image, floating(image), f"{dim}D {dtype.__name__}"


def recursive():
    for dim, dtype, image, f, tag in cases():
        sigma = float(check.rng.uniform(0.6, 3.0))
        for axis, order, normalize in itertools.product(range(dim), (0, 1, 2), (0, 1)):
            if dtype != np.float32 and (normalize or axis):
                continue
            got = ours("recursive_gaussian", "recursive_gaussian", image, axis=axis, order=order, sigma=sigma, normalize=normalize)
            want = reference("RecursiveGaussianImageFilter", f, Direction=axis, Order=order, Sigma=sigma, NormalizeAcrossScale=bool(normalize))
            agree("recursive_gaussian", got, want, tag=(tag, axis, order, normalize))

        got = ours("smoothing_recursive_gaussian", "smoothing_recursive_gaussian", image, sigma=sigma)
        want = reference("SmoothingRecursiveGaussianImageFilter", f, Sigma=sigma)
        agree("smoothing_recursive_gaussian", got, want, tag=tag)
        sigmas = [float(s) for s in check.rng.uniform(0.6, 3.0, dim)]
        got = ours("smoothing_recursive_gaussian", "smoothing_recursive_gaussian", image, sigma=sigmas)
        want = reference("SmoothingRecursiveGaussianImageFilter", f, SigmaArray=sigmas)
        agree("smoothing_recursive_gaussian", got, want, tag=(tag, sigmas))

        for normalize in (0, 1):
            kwargs = dict(Sigma=sigma, NormalizeAcrossScale=bool(normalize))
            for operation, name in (
                ("gradient_magnitude_recursive_gaussian", "GradientMagnitudeRecursiveGaussianImageFilter"),
                ("laplacian_recursive_gaussian", "LaplacianRecursiveGaussianImageFilter"),
            ):
                got = ours(operation, operation, image, sigma=sigma, normalize=normalize)
                agree(operation, got, reference(name, f, **kwargs), tag=(tag, normalize))
            gradient(dim, image, f, sigma, normalize, tag)
            hessian(dim, image, f, sigma, normalize, tag)


def gradient(dim, image, f, sigma, normalize, tag):
    # The wrapped 3D ITK filter produces two-component vectors that are zero, so
    # the reference is composed from ITK's one-axis filter: the derivative per
    # pixel divided by the spacing, turned by the direction matrix. In 2D the
    # composition is checked against the ITK gradient filter as well.
    spacing = np.array(image.GetSpacing())
    parts = []
    for d in range(dim):
        out = f
        for axis in range(dim):
            out = reference("RecursiveGaussianImageFilter", out, Direction=axis, Order=int(axis == d), Sigma=sigma)
        parts.append(array(out).astype(float) / spacing[d] * (sigma if normalize else 1.0))
    direction = itk.array_from_matrix(image.GetDirection())
    physical = np.stack(parts, -1) @ direction.T
    if dim == 2:
        g = itk.GradientRecursiveGaussianImageFilter.New(f, Sigma=sigma, NormalizeAcrossScale=bool(normalize))
        g.Update()
        scale = max(np.abs(physical).max(), 1.0)
        check.expect("gradient composition", np.abs(array(g.GetOutput()) - physical).max() <= TOL * scale, tag)
    for c in range(dim):
        got = ours("gradient_recursive_gaussian", "gradient_recursive_gaussian", image, sigma=sigma, normalize=normalize, component=c)
        agree("gradient_recursive_gaussian", got, physical[..., c].astype(np.float32), tag=(tag, c, normalize))


def hessian(dim, image, f, sigma, normalize, tag):
    h = itk.HessianRecursiveGaussianImageFilter.New(f, Sigma=sigma, NormalizeAcrossScale=bool(normalize))
    h.Update()
    want = array(h.GetOutput())
    for c in range(dim * (dim + 1) // 2):
        got = ours("hessian_recursive_gaussian", "hessian_recursive_gaussian", image, sigma=sigma, normalize=normalize, component=c)
        agree("hessian_recursive_gaussian", got, want[..., c], tag=(tag, c, normalize))


def discrete():
    for dim, dtype, image, f, tag in cases():
        for use, width, error in ((1, 32, 0.01), (0, 32, 0.001), (1, 4, 0.01)):
            variance = [float(v) for v in check.rng.uniform(0.0, 6.0, dim)]
            got = ours("discrete_gaussian", "discrete_gaussian", image, variance=variance, use_spacing=use, max_width=width, max_error=error)
            want = reference("DiscreteGaussianImageFilter", f, Variance=variance, UseImageSpacing=bool(use), MaximumKernelWidth=width, MaximumError=error)
            agree("discrete_gaussian", got, want, tag=(tag, variance, use, width))

        # ITK 5.4 returns the negative of an odd derivative (a rising ramp
        # gets a negative one), so the reference is turned round.
        for order in ([1] + [0] * (dim - 1), [0] * (dim - 1) + [2], [1] * dim, [3] + [0] * (dim - 1)):
            for normalize in (0, 1):
                variance = [float(v) for v in check.rng.uniform(0.2, 4.0, dim)]
                got = ours("discrete_gaussian_derivative", "discrete_gaussian_derivative", image, variance=variance, order=order, normalize=normalize)
                want = reference("DiscreteGaussianDerivativeImageFilter", f, Variance=variance, Order=order, NormalizeAcrossScale=bool(normalize))
                sign = -1.0 if sum(order) % 2 else 1.0
                agree("discrete_gaussian_derivative", got, (sign * array(want)).astype(np.float32), tag=(tag, order, normalize))

        for repetitions in (0, 1, 4):
            got = ours("binomial_blur", "binomial_blur", image, repetitions=repetitions)
            want = reference("BinomialBlurImageFilter", f, Repetitions=repetitions)
            agree("binomial_blur", got, want, tag=(tag, repetitions))

    # The kernel itself, read from ITK's response to an impulse. Above a variance
    # of about 50 ITK's Bessel functions lose accuracy and the kernels part.
    for variance, error, width in ((0.0, 0.01, 32), (0.3, 0.01, 32), (2.0, 0.001, 32), (9.0, 0.01, 5), (30.0, 0.01, 100)):
        x = np.zeros((1, 201), np.float64)
        x[0, 100] = 1
        D = itk.Image[itk.D, 2]
        g = itk.DiscreteGaussianImageFilter[D, D].New(itk.image_from_array(x))
        g.SetVariance([variance, 0.0])
        g.SetMaximumError(error)
        g.SetMaximumKernelWidth(width)
        g.Update()
        response = array(g.GetOutput())[0]
        done = check.run("gaussian_operator", "gaussian_operator", [], variance=variance, max_error=error, max_width=width)
        if done is not None:
            kernel = np.array([float(v) for v in done[1].split()])
            radius = len(kernel) // 2
            ok = np.abs(response[100 - radius : 101 + radius] - kernel).max() < 2e-7
            ok = ok and np.abs(response).sum() - np.abs(response[100 - radius : 101 + radius]).sum() < 1e-12
            check.expect("gaussian_operator", ok, (variance, error, width, len(kernel)))


def features():
    for dim, dtype, image, f, tag in cases():
        spacing = np.array(image.GetSpacing())
        # ITK divides by the spacing once whatever the order; the derivative of
        # order n needs spacing to the n.
        for axis, order, use in itertools.product(range(dim), (1, 2, 3, 4), (0, 1)):
            if dtype != np.float32 and (axis or order > 2):
                continue
            got = ours("derivative", "derivative", image, axis=axis, order=order, use_spacing=use)
            want = array(reference("DerivativeImageFilter", f, Direction=axis, Order=order, UseImageSpacing=bool(use)))
            if use:
                want = want * float(spacing[axis]) ** (1 - order)
            agree("derivative", got, want.astype(np.float32), tag=(tag, axis, order, use))

        agree("sobel", ours("sobel", "sobel", image), reference("SobelEdgeDetectionImageFilter", f), tag=tag)

        for use in (0, 1):
            got = ours("laplacian_sharpening", "laplacian_sharpening", image, use_spacing=use)
            want = reference("LaplacianSharpeningImageFilter", f, UseImageSpacing=bool(use))
            agree("laplacian_sharpening", got, want, tag=(tag, use))

        # ITK works in single precision, truncates integer results, and only
        # clamps them with Clamp on. Ours rounds and saturates a double result,
        # so for integers the reference is the same formula, in double, on the
        # blur ITK computes.
        spread = float(np.ptp(array(image).astype(float)))
        for amount, threshold in ((0.5, 0.0), (2.0, 0.05 * spread), (4.0, 0.0)):
            sigma = float(check.rng.uniform(0.7, 2.5))
            got = ours("unsharp_mask", "unsharp_mask", image, sigma=sigma, amount=amount, threshold=threshold)
            if np.issubdtype(dtype, np.integer):
                info = np.iinfo(dtype)
                value = array(image).astype(float)
                blur = reference("SmoothingRecursiveGaussianImageFilter", f, Sigma=sigma)
                difference = value - array(blur).astype(float)
                excess = np.abs(difference) - threshold
                want = value + np.where(excess > 0, excess * np.sign(difference) * amount, 0)
                # A half goes away from zero, as itk-rust converts.
                want = np.clip(np.sign(want) * np.floor(np.abs(want) + 0.5), info.min, info.max)
                agree("unsharp_mask", got, want, tol=0, relative=False, tag=(tag, amount, threshold))
            else:
                want = reference("UnsharpMaskImageFilter", f, Sigmas=[sigma] * dim, Amount=amount, Threshold=threshold, Clamp=False)
                agree("unsharp_mask", got, want, tag=(tag, amount, threshold))

        for radius in (1, 2):
            got = ours("noise", "noise", image, radius=radius)
            agree("noise", got, reference("NoiseImageFilter", f, Radius=[radius] * dim), tag=(tag, radius))

        # No ITK wrapper takes an arbitrary operator, so the equal-weight one is
        # compared with the mean filter and a lopsided one with NumPy.
        radius = [2, 1, 1][:dim]
        count = int(np.prod([2 * r + 1 for r in radius]))
        got = ours("neighborhood_operator", "neighborhood_operator", image, radius=radius, kernel=[1.0 / count] * count)
        agree("neighborhood_operator", got, reference("MeanImageFilter", f, Radius=radius), tag=tag)
        kernel = check.rng.normal(size=count)
        got = ours("neighborhood_operator", "neighborhood_operator", image, radius=radius, kernel=[float(k) for k in kernel])
        shape = [2 * r + 1 for r in radius[::-1]]
        padded = np.pad(array(f).astype(float), [(r, r) for r in radius[::-1]], mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, shape)
        want = windows.reshape(array(f).shape + (-1,)) @ kernel
        agree("neighborhood_operator", got, want.astype(np.float32), tag=(tag, "lopsided"))


def edges():
    for dim, dtype, image, f, tag in cases():
        # Few distinct values, to meet the ties and zeros.
        values = check.rng.integers(-2, 3, SIZES[dim][::-1]).astype(np.float32)
        if np.issubdtype(dtype, np.unsignedinteger):
            values = np.abs(values)
        small = check.image(dtype, SIZES[dim], array=values.astype(dtype))
        got = ours("zero_crossing", "zero_crossing", small)
        agree("zero_crossing", got, array(reference("ZeroCrossingImageFilter", floating(small))), tol=0, relative=False, tag=tag)

        for variance in (0.5, 3.0):
            got = ours("zero_crossing_edges", "zero_crossing_edges", image, variance=variance)
            want = reference("ZeroCrossingBasedEdgeDetectionImageFilter", f, Variance=variance)
            agree("zero_crossing_edges", got, array(want), tol=0, relative=False, tag=(tag, variance))

        spread = float(np.ptp(array(image).astype(float)))
        for variance, low, high in ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.02, 0.08), (4.0, 0.01, 0.03)):
            low, high = low * spread, high * spread
            got = ours("canny", "canny", image, variance=variance, lower=low, upper=high)
            want = reference("CannyEdgeDetectionImageFilter", f, Variance=variance, LowerThreshold=low, UpperThreshold=high)
            agree("canny", got, array(want), tol=0, relative=False, tag=(tag, variance, low, high))

        binary = (check.rng.random(SIZES[dim][::-1]) < 0.6).astype(dtype)
        binary_image = check.image(dtype, SIZES[dim], array=binary)
        for radius in (1, 2):
            got = ours("contour", "contour", binary_image, radius=radius, foreground=1, background=0)
            want = reference("SimpleContourExtractorImageFilter", floating(binary_image), Radius=[radius] * dim, InputForegroundValue=1.0, InputBackgroundValue=0.0, OutputForegroundValue=1.0, OutputBackgroundValue=0.0)
            agree("contour", got, array(want), tol=0, relative=False, tag=(tag, radius))


def smoothing():
    for dim, dtype, image, f, tag in cases():
        spread = float(np.ptp(array(image).astype(float)))
        for domain, relative_range in ((1.0, 0.1), (2.5, 0.3)):
            range_sigma = relative_range * spread
            got = ours("bilateral", "bilateral", image, domain_sigma=domain, range_sigma=range_sigma)
            want = reference("BilateralImageFilter", f, DomainSigma=domain, RangeSigma=range_sigma)
            agree("bilateral", got, want, tag=(tag, domain, range_sigma))

        for use, iterations, step, conductance, interval in ((1, 1, 0.04, 2.0, 1), (1, 5, 0.03, 1.0, 1), (0, 4, 0.06, 0.6, 3)):
            settings = dict(NumberOfIterations=iterations, TimeStep=step, ConductanceParameter=conductance, UseImageSpacing=bool(use), ConductanceScalingUpdateInterval=interval)
            for operation, name in (
                ("gradient_anisotropic_diffusion", "GradientAnisotropicDiffusionImageFilter"),
                ("curvature_anisotropic_diffusion", "CurvatureAnisotropicDiffusionImageFilter"),
            ):
                got = ours(operation, operation, image, iterations=iterations, time_step=step, conductance=conductance, use_spacing=use, interval=interval)
                agree(operation, got, reference(name, f, **settings), tag=(tag, use, iterations))

        for use, iterations in ((1, 1), (1, 6), (0, 3)):
            got = ours("curvature_flow", "curvature_flow", image, iterations=iterations, time_step=0.05, use_spacing=use)
            want = reference("CurvatureFlowImageFilter", f, NumberOfIterations=iterations, TimeStep=0.05, UseImageSpacing=bool(use))
            agree("curvature_flow", got, want, tag=(tag, use, iterations))

        threshold = float(np.median(array(image)))
        for radius, iterations in ((1, 3), (2, 1), (2, 4), (3, 2), (4, 1)):
            got = ours("min_max_curvature_flow", "min_max_curvature_flow", image, iterations=iterations, time_step=0.05, radius=radius)
            want = reference("MinMaxCurvatureFlowImageFilter", f, NumberOfIterations=iterations, TimeStep=0.05, StencilRadius=radius)
            agree("min_max_curvature_flow", got, want, tag=(tag, radius, iterations))
            got = ours("binary_min_max_curvature_flow", "binary_min_max_curvature_flow", image, iterations=iterations, time_step=0.05, radius=radius, threshold=threshold)
            want = reference("BinaryMinMaxCurvatureFlowImageFilter", f, NumberOfIterations=iterations, TimeStep=0.05, StencilRadius=radius, Threshold=threshold)
            agree("binary_min_max_curvature_flow", got, want, tag=(tag, radius, iterations))


def measures():
    for dim, dtype, image, f, tag in cases():
        F = types_of(dim)
        sigma = float(check.rng.uniform(0.8, 2.0))
        h = itk.HessianRecursiveGaussianImageFilter.New(f, Sigma=sigma)
        h.Update()
        tensor = h.GetOutput()
        gamma = 0.05 * float(np.ptp(array(image).astype(float)))
        for dimension, bright, scale in itertools.product(range(dim), (0, 1), (0, 1)):
            if dtype != np.float32 and (bright, scale) != (1, 1):
                continue
            m = itk.HessianToObjectnessMeasureImageFilter[type(tensor), F].New(tensor)
            m.SetObjectDimension(dimension)
            m.SetBrightObject(bool(bright))
            m.SetScaleObjectnessMeasure(bool(scale))
            m.SetAlpha(0.4)
            m.SetBeta(0.7)
            m.SetGamma(gamma)
            m.Update()
            got = ours("objectness", "objectness", image, sigma=sigma, dimension=dimension, bright=bright, scale=scale, alpha=0.4, beta=0.7, gamma=gamma)
            agree("objectness", got, m.GetOutput(), tag=(tag, dimension, bright, scale))
        if dim == 3:
            for alpha1, alpha2 in ((0.5, 2.0), (1.0, 0.8)):
                v = itk.Hessian3DToVesselnessMeasureImageFilter[itk.F].New(tensor)
                v.SetAlpha1(alpha1)
                v.SetAlpha2(alpha2)
                v.Update()
                got = ours("vesselness", "vesselness", image, sigma=sigma, alpha1=alpha1, alpha2=alpha2)
                agree("vesselness", got, v.GetOutput(), tag=(tag, alpha1, alpha2))

        for equispaced, non_negative in ((0, 1), (1, 1), (0, 0)):
            m = itk.HessianToObjectnessMeasureImageFilter[type(tensor), F].New()
            m.SetGamma(gamma)
            multi = itk.MultiScaleHessianBasedMeasureImageFilter[F, type(tensor), F].New(f)
            multi.SetHessianToMeasureFilter(m)
            multi.SetSigmaMinimum(0.7)
            multi.SetSigmaMaximum(2.4)
            multi.SetNumberOfSigmaSteps(4)
            if equispaced:
                multi.SetSigmaStepMethodToEquispaced()
            multi.SetNonNegativeHessianBasedMeasure(bool(non_negative))
            multi.SetGenerateScalesOutput(True)
            multi.Update()
            options = dict(minimum=0.7, maximum=2.4, steps=4, equispaced=equispaced, non_negative=non_negative, gamma=gamma)
            got = ours("multi_scale", "multi_scale", image, **options)
            agree("multi_scale", got, multi.GetOutput(), tag=(tag, equispaced, non_negative))
            got = ours("multi_scale scales", "multi_scale", image, scales=1, **options)
            agree("multi_scale scales", got, multi.GetScalesOutput(), tag=(tag, equispaced, non_negative))


def neighbourhoods():
    """The filters of these modules that itk-rust already had."""
    for dim, dtype, image, f, tag in cases():
        # ITK truncates an integer mean; ours rounds, so compare in float.
        for radius in (1, 2):
            got = ours("median", "median", image, radius=radius)
            agree("median", got, array(reference("MedianImageFilter", f, Radius=[radius] * dim)), tol=0, relative=False, tag=(tag, radius))
            mean = array(reference("MeanImageFilter", f, Radius=[radius] * dim)).astype(float)
            if np.issubdtype(dtype, np.integer):
                mean = np.floor(mean + 0.5)
                got = ours("mean", "mean", image, radius=radius)
                agree("mean", got, mean, tol=0, relative=False, tag=(tag, radius))
            else:
                got = ours("mean", "mean", image, radius=radius)
                agree("mean", got, mean.astype(np.float32), tag=(tag, radius))
        agree("laplacian", ours("laplacian", "laplacian", image), reference("LaplacianImageFilter", f), tag=tag)

        # ITK repeats the edge pixel for the gradient, itk-rust takes one-sided
        # differences at the border, so only the interior is compared.
        interior = (slice(1, -1),) * dim
        got = ours("gradient_magnitude", "gradient_magnitude", image)
        agree("gradient_magnitude interior", got, reference("GradientMagnitudeImageFilter", f), region=interior, tag=tag)
        V = itk.Image[itk.CovariantVector[itk.F, dim], dim]
        g = itk.GradientImageFilter[types_of(dim), itk.F, itk.F].New(f)
        g.Update()
        want = array(g.GetOutput())
        for c in range(dim):
            got = ours("gradient", "gradient", image, component=c)
            agree("gradient interior", got, want[..., c], region=interior, tag=(tag, c))


def vector_image(arrays, spacing, origin, direction):
    """An ITK image of float vectors with one component per array."""
    dim, count = arrays[0].ndim, len(arrays)
    V = itk.Image[itk.Vector[itk.F, count], dim]
    image = V.New()
    image.SetRegions([int(s) for s in arrays[0].shape[::-1]])
    image.Allocate()
    itk.array_view_from_image(image)[...] = np.stack(arrays, -1)
    image.SetSpacing([float(v) for v in spacing])
    image.SetOrigin([float(v) for v in origin])
    image.SetDirection(itk.matrix_from_array(direction))
    return image


def vectors():
    for dim, dtype, image, f, tag in cases():
        direction = itk.array_from_matrix(image.GetDirection())
        spacing = list(image.GetSpacing())
        origin = list(image.GetOrigin())
        # As many components as axes, the only vector images ITK wraps here.
        images = [image] + [
            check.image(dtype, SIZES[dim], spacing=spacing, origin=origin, direction=direction)
            for _ in range(dim - 1)
        ]
        paths = [check.path(i) for i in images]
        vector = vector_image([array(floating(i)) for i in images], spacing, origin, direction)

        def scalar(values):
            out = itk.image_from_array(np.ascontiguousarray(values.astype(np.float32)))
            out.CopyInformation(image)
            return out

        for principal, use in itertools.product((0, 1), (0, 1)):
            m = itk.VectorGradientMagnitudeImageFilter[type(vector), itk.F].New(vector)
            m.SetUsePrincipleComponents(bool(principal))
            if use:
                m.SetUseImageSpacingOn()
            else:
                m.SetUseImageSpacingOff()
            m.Update()
            done = check.run("vector_gradient_magnitude", "vector_gradient_magnitude", paths, principal=principal, use_spacing=use)
            if done is not None:
                agree("vector_gradient_magnitude", done[0], m.GetOutput(), tag=(tag, principal, use))

        for use, iterations, conductance in ((1, 1, 1.0), (1, 4, 2.0), (0, 3, 0.8)):
            d = itk.VectorGradientAnisotropicDiffusionImageFilter[type(vector), type(vector)].New(vector)
            d.SetNumberOfIterations(iterations)
            d.SetTimeStep(0.03)
            d.SetConductanceParameter(conductance)
            d.SetUseImageSpacing(bool(use))
            d.Update()
            want = array(d.GetOutput())
            for c in range(dim):
                done = check.run("vector_gradient_anisotropic_diffusion", "vector_gradient_anisotropic_diffusion", paths, iterations=iterations, time_step=0.03, conductance=conductance, use_spacing=use, component=c)
                if done is not None:
                    agree("vector_gradient_anisotropic_diffusion", done[0], scalar(want[..., c]), tag=(tag, use, iterations, c))

        # The flow diverges for long vectors, so scale them down.
        scaled = [array(floating(i)) / (4 * max(float(np.abs(array(i).astype(float)).max()), 1.0)) for i in images]
        paths = [check.path(scalar(a)) for a in scaled]
        vector = vector_image([a.astype(np.float32) for a in scaled], spacing, origin, direction)
        for iterations, noise_level in ((1, 200.0), (6, 2.0)):
            flow = itk.GradientVectorFlowImageFilter[type(vector), type(vector), itk.F].New(vector)
            flow.SetIterationNum(iterations)
            flow.SetNoiseLevel(noise_level)
            # ITK takes its own time step whatever is set here.
            flow.SetTimeStep(123.0)
            flow.Update()
            want = array(flow.GetOutput())
            for c in range(dim):
                done = check.run("gradient_vector_flow", "vector_gradient_vector_flow", paths, iterations=iterations, noise_level=noise_level, component=c)
                if done is not None:
                    agree("gradient_vector_flow", done[0], scalar(want[..., c]), tag=(tag, iterations, c))

        for width in (1, 2, 3):
            g = itk.DifferenceOfGaussiansGradientImageFilter[types_of(dim), itk.F].New(f)
            g.SetWidth(width)
            g.Update()
            want = array(g.GetOutput())
            # The wrapped output keeps ITK's component order, x first.
            for c in range(dim):
                got = ours("difference_of_gaussians_gradient", "difference_of_gaussians_gradient", image, width=width, component=c)
                agree("difference_of_gaussians_gradient", got, scalar(want[..., c]), tag=(tag, width, c))


def four_dimensions():
    image = check.image(np.int16, (7, 6, 5, 4), direction=np.eye(4))
    f = floating(image)
    got = ours("4D smoothing_recursive_gaussian", "smoothing_recursive_gaussian", image, sigma=1.5)
    agree("4D smoothing_recursive_gaussian", got, reference("SmoothingRecursiveGaussianImageFilter", f, Sigma=1.5))
    got = ours("4D discrete_gaussian", "discrete_gaussian", image, variance=2.0)
    agree("4D discrete_gaussian", got, reference("DiscreteGaussianImageFilter", f, Variance=2.0))
    got = ours("4D binomial_blur", "binomial_blur", image, repetitions=2)
    agree("4D binomial_blur", got, reference("BinomialBlurImageFilter", f, Repetitions=2))


for group in (recursive, discrete, features, edges, smoothing, measures, neighbourhoods, vectors, four_dimensions):
    group()
check.finish()
