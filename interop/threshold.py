"""Compares the automatic thresholds of itk-rust with ITK.

usage: threshold.py RUNNER WORKDIR, where RUNNER is the built
`run_threshold` example of the `itk` crate.
"""
import collections
import pathlib
import subprocess
import sys

import numpy as np
import itk

# `python -I` leaves the script's own directory off the path.
sys.path.append(str(pathlib.Path(__file__).resolve().parent))
from common import Check, TYPES  # noqa: E402

METHODS = {
    "huang": "Huang",
    "intermodes": "Intermodes",
    "iso-data": "IsoData",
    "maximum-entropy": "MaximumEntropy",
    "moments": "Moments",
    "otsu": "Otsu",
    "renyi-entropy": "RenyiEntropy",
    "shanbhag": "Shanbhag",
    "yen": "Yen",
}
# Bins that no pixel falls in make several thresholds equally good: they split
# the pixels identically. ITK's choice among them depends on rounding in these;
# itk-rust takes the lowest. The split must still be the same.
ROUNDING_TIES = {"otsu", "renyi-entropy", "shanbhag"}
# On images, only these two are seen to report a different tied threshold.
IMAGE_TIES = {"renyi-entropy", "shanbhag"}

H = itk.Histogram[itk.D]


def histogram(counts, lower, upper):
    h = H.New()
    h.SetMeasurementVectorSize(1)
    size = itk.Array[itk.UL](1)
    size[0] = len(counts)
    low = itk.Array[itk.D](1)
    low[0] = float(lower)
    high = itk.Array[itk.D](1)
    high[0] = float(upper)
    h.Initialize(size, low, high)
    for i, count in enumerate(counts):
        h.SetFrequency(i, int(count))
    return h


def itk_threshold(method, h):
    calculator = getattr(itk, METHODS[method] + "ThresholdCalculator")[H, itk.D].New()
    calculator.SetInput(h)
    try:
        calculator.Update()
    except RuntimeError:
        return "error"
    return calculator.GetThreshold()


def random_counts(rng):
    n = int(rng.choice([2, 3, 5, 8, 16, 32, 64, 128]))
    kind = rng.integers(5)
    x = np.arange(n)
    if kind == 0:
        c = rng.integers(0, 100, n)
    elif kind == 1:
        a, b = rng.uniform(0, n, 2)
        s, t = rng.uniform(0.5, n / 4 + 1, 2)
        c = (rng.uniform(10, 1000) * np.exp(-((x - a) / s) ** 2)
             + rng.uniform(10, 1000) * np.exp(-((x - b) / t) ** 2)).astype(int)
        c += rng.integers(0, 3, n)
    elif kind == 2:
        c = rng.integers(0, 50, n) * (rng.random(n) < 0.3)
    elif kind == 3:
        c = np.zeros(n, int)
        k = rng.integers(1, min(n, 4) + 1)
        c[rng.choice(n, k, replace=False)] = rng.integers(1, 100, k)
    else:
        c = rng.integers(1, 1000, n)
        c[0] += rng.integers(0, 100000)
    if c.sum() == 0:
        c[rng.integers(n)] = 5
    return [int(v) for v in c]


def same_split(counts, h, a, b):
    """Whether two thresholds put the same occupied bins in the lower class."""
    centres = [h.GetMeasurement(i, 0) for i, c in enumerate(counts) if c]
    return [m <= a for m in centres] == [m <= b for m in centres]


def calculators(check):
    """Every method on random histograms, given directly."""
    for method in METHODS:
        groups = collections.defaultdict(list)
        for _ in range(600):
            counts = random_counts(check.rng)
            occupied = sum(1 for c in counts if c)
            n = len(counts)
            if method in ("huang", "moments"):
                # ITK 5.4.8 takes Huang's class means in intensity units,
                # rounded to whole numbers, and leaves out the first bin, so
                # it is the published method only for bins centred on 0, 1, ...
                # Its moments use intensities too, and lose precision.
                bounds = (-0.5, n - 0.5)
            else:
                bounds = [(-0.5, n - 0.5), (0.0, float(n)), (-312.25, 1807.5), (0.0, 1.0), (1000.125, 1003.0)][
                    check.rng.integers(5)]
            # With two occupied bins Moments is decided by rounding.
            if method == "moments" and occupied < 3:
                continue
            # ITK 5.4.8 never returns from RenyiEntropy with one occupied bin.
            if method == "renyi-entropy" and occupied < 2:
                continue
            groups[bounds].append(counts)
        for (lower, upper), batch in groups.items():
            done = check.run("calculator " + method, "calculate", [], method=method,
                             counts=";".join(",".join(map(str, c)) for c in batch),
                             lower=repr(lower), upper=repr(upper))
            if done is None:
                continue
            answers = done[1].split()
            check.expect("calculator " + method, len(answers) == len(batch), "answer count")
            for counts, answer in zip(batch, answers):
                h = histogram(counts, lower, upper)
                want = itk_threshold(method, h)
                if answer == "error" or want == "error":
                    ok = answer == want
                else:
                    ok = float(answer) == want
                    if not ok and method in ROUNDING_TIES:
                        ok = same_split(counts, h, float(answer), want)
                    if not ok and method == "renyi-entropy":
                        # Renyi's result is a weighted mean of three bins with
                        # weights adding to one. When the three are the same
                        # bin ITK's rounding can fall just short of it and cut
                        # to the bin below; itk-rust rounds as exact arithmetic
                        # would. Nothing else is accepted.
                        i = [h.GetMeasurement(k, 0) for k in range(len(counts))].index(float(answer))
                        ok = i > 0 and want == h.GetMeasurement(i - 1, 0)
                check.expect("calculator " + method, ok, (counts, lower, upper, answer, want))


def huang_reference(image, bins, auto, dtype):
    """ITK's Huang on the same counts in bins centred on 0, 1, ..."""
    maker = itk.ImageToHistogramFilter[type(image)].New()
    maker.SetInput(image)
    size = itk.Array[itk.UL](1)
    size[0] = bins
    maker.SetHistogramSize(size)
    maker.SetAutoMinimumMaximum(auto)
    maker.Update()
    h = maker.GetOutput()
    counts = [h.GetFrequency(i) for i in range(bins)]
    index = int(itk_threshold("huang", histogram(counts, -0.5, bins - 0.5)))
    value = h.GetMeasurement(index, 0)
    threshold = dtype(value) if dtype in (np.float32, np.float64) else dtype(int(value))
    array = itk.array_from_image(image)
    return np.where(array <= threshold, 255, 0).astype(np.uint8), float(threshold)


def filters(check):
    """The threshold filters on images."""
    sizes = [(23, 31), (17, 19, 11)]
    for dtype in TYPES + [np.float64]:
        # (bins, auto minimum and maximum); None leaves ITK's default.
        settings = [(None, None), (64, None)]
        if dtype == np.uint8:
            settings.append((100, True))
        if dtype in (np.int16, np.uint16):
            settings.append((None, False))
        for size in sizes:
            image = check.image(dtype, size)
            path = check.path(image)
            for bins, auto in settings:
                for method, name in METHODS.items():
                    tag = (method, dtype.__name__, size, bins, auto)
                    ImageType = type(image)
                    MaskType = itk.Image[itk.UC, len(size)]
                    f = getattr(itk, name + "ThresholdImageFilter")[ImageType, MaskType].New()
                    f.SetInput(image)
                    if bins is not None:
                        f.SetNumberOfHistogramBins(bins)
                    if auto is not None:
                        f.SetAutoMinimumMaximum(auto)
                    options = {"method": method}
                    if bins is not None:
                        options["bins"] = bins
                    if auto is not None:
                        options["auto"] = str(auto).lower()
                    # ITK's Huang is the published method only for bins one
                    # wide and centred on 0, 1, ...: its defaults on 8 bits.
                    unit_bins = dtype == np.uint8 and bins is None and auto is None
                    if method == "huang" and not unit_bins:
                        want, threshold = huang_reference(image, bins or 256, f.GetAutoMinimumMaximum(), dtype)
                        want_geometry = False
                    else:
                        try:
                            f.Update()
                        except RuntimeError:
                            out = check.path()
                            args = [check.runner, "histogram-threshold", str(out), str(path)]
                            for key, value in options.items():
                                args += ["--" + key, str(value)]
                            failed = subprocess.run(args, capture_output=True).returncode != 0
                            check.expect("filter " + method, failed, (tag, "ITK fails, itk-rust does not"))
                            continue
                        want = f.GetOutput()
                        threshold = float(f.GetThreshold())
                        want_geometry = True
                    done = check.run("filter " + method, "histogram-threshold", [path], **options)
                    if done is None:
                        continue
                    got, text = done
                    check.compare("filter " + method, got, want, geometry=want_geometry, tag=tag)
                    if method not in IMAGE_TIES:
                        check.expect("threshold " + method, float(text) == threshold, (tag, text, threshold))
                    if not want_geometry:
                        same = np.allclose(np.array(got.GetSpacing()), np.array(image.GetSpacing()), atol=1e-5)
                        same = same and np.allclose(np.array(got.GetOrigin()), np.array(image.GetOrigin()), atol=1e-5)
                        same = same and np.allclose(itk.array_from_matrix(got.GetDirection()),
                                                    itk.array_from_matrix(image.GetDirection()), atol=1e-5)
                        check.expect("filter huang geometry", same, tag)


def main():
    check = Check()
    calculators(check)
    filters(check)
    check.finish()


if __name__ == "__main__":
    main()
