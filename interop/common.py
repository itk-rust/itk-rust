"""Shared helpers for comparing itk-rust with the reference ITK.

A comparison script drives a small Rust runner:

    <runner> OPERATION OUTPUT INPUT... [--key value]...

and compares the file it writes with what ITK computes from the same inputs.
All data is synthetic.
"""
import collections
import pathlib
import subprocess
import sys

import numpy as np
import itk

TYPES = [np.uint8, np.int16, np.uint16, np.float32]


class Check:
    def __init__(self, seed=1):
        if len(sys.argv) != 3:
            sys.exit("usage: script RUNNER WORKDIR")
        self.runner = sys.argv[1]
        self.dir = pathlib.Path(sys.argv[2])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng(seed)
        self.total = 0
        self.failures = collections.defaultdict(list)
        self.files = 0

    def image(self, dtype, size, spacing=None, origin=None, direction=None, array=None):
        """A random image: a bright ellipsoid with noise. size is in ITK order."""
        nd = len(size)
        if array is None:
            z = np.indices(size[::-1]).astype(float)
            blob = sum(((z[k] - s / 2) / s) ** 2 for k, s in enumerate(size[::-1]))
            base = np.where(blob < 0.12, 150, 40) + self.rng.normal(0, 30, size[::-1])
            if dtype == np.int16:
                base = base * 7 - 600
            elif dtype == np.uint16:
                base = base * 100
            elif dtype == np.float32:
                base = base / 7.3
            if np.issubdtype(dtype, np.integer):
                info = np.iinfo(dtype)
                base = np.clip(np.round(base), info.min, info.max)
            array = base.astype(dtype)
        if spacing is None:
            spacing = self.rng.uniform(0.4, 3.0, nd)
        if origin is None:
            origin = self.rng.uniform(-50, 50, nd)
        if direction is None:
            direction, _ = np.linalg.qr(self.rng.normal(size=(nd, nd)))
        out = itk.image_from_array(np.ascontiguousarray(array))
        out.SetSpacing([float(v) for v in spacing])
        out.SetOrigin([float(v) for v in origin])
        out.SetDirection(itk.matrix_from_array(np.asarray(direction, dtype=float)))
        return out

    def path(self, image=None):
        """A fresh .nrrd path, written with image if one is given."""
        self.files += 1
        p = self.dir / f"{self.files}.nrrd"
        if image is not None:
            itk.imwrite(image, str(p))
        return p

    def run(self, name, operation, inputs, **options):
        """Runs the runner and returns (output image, standard output), or None."""
        out = self.path()
        args = [self.runner, operation, str(out), *map(str, inputs)]
        for key, value in options.items():
            if isinstance(value, (list, tuple)):
                value = ",".join(map(str, value))
            args += ["--" + key.replace("_", "-"), str(value)]
        done = subprocess.run(args, capture_output=True, text=True)
        if done.returncode != 0:
            self.expect(name, False, (operation, options, done.stderr.strip()[:300]))
            return None
        image = itk.imread(str(out)) if out.exists() else None
        return image, done.stdout

    def expect(self, name, ok, detail=""):
        self.total += 1
        if not ok:
            self.failures[name].append(detail)

    def compare(self, name, got, want, tol=0.0, relative=False, region=None, geometry=True, tag=""):
        """Compares two images (want may be a NumPy array)."""
        g = itk.array_from_image(got).astype(np.float64)
        array = isinstance(want, np.ndarray)
        w = np.asarray(want if array else itk.array_from_image(want)).astype(np.float64)
        if g.shape != w.shape:
            self.expect(name, False, (tag, "shape", g.shape, w.shape))
            return
        same = np.where(np.isfinite(g) & np.isfinite(w), np.abs(g - w), np.where((g == w) | (np.isnan(g) & np.isnan(w)), 0.0, np.inf))
        if region is not None:
            same = same[region]
            w = w[region]
        limit = tol * max(float(np.abs(w[np.isfinite(w)]).max(initial=0.0)), 1.0) if relative else tol
        worst = float(same.max(initial=0.0))
        self.expect(name, worst <= limit, (tag, "pixels", int((same > limit).sum()), "of", same.size, "max", worst))
        if geometry and not array:
            ok = tuple(itk.size(got)) == tuple(itk.size(want))
            for a, b in ((got.GetSpacing(), want.GetSpacing()), (got.GetOrigin(), want.GetOrigin())):
                ok = ok and np.allclose(np.array(a), np.array(b), atol=1e-5)
            ok = ok and np.allclose(itk.array_from_matrix(got.GetDirection()), itk.array_from_matrix(want.GetDirection()), atol=1e-5)
            self.expect(name + " geometry", ok, (tag, tuple(got.GetOrigin()), tuple(want.GetOrigin())))

    def finish(self):
        failed = sum(map(len, self.failures.values()))
        print(f"checks {self.total}, failed {failed}")
        for name, details in self.failures.items():
            print("==", name, len(details))
            for detail in details[:3]:
                print("  ", detail)
        sys.exit(1 if failed else 0)
