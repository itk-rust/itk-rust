"""Cross-check the `itk` command against the reference ITK.

Files, DICOM, transform files, and a few filters, in both directions.

    python -I interop/cli.py path/to/itk WORKDIR
"""
import subprocess, sys, pathlib
import numpy as np, itk

BIN = sys.argv[1]
D = pathlib.Path(sys.argv[2]); D.mkdir(parents=True, exist_ok=True)
fails, passes = [], 0

def run(*args):
    return subprocess.run([BIN, *map(str, args)], check=True, capture_output=True, text=True).stdout

def check(name, ok, detail=""):
    global passes
    if ok: passes += 1
    else: fails.append(f"{name}: {detail}")

def geom(im):
    return (np.array(itk.size(im)), np.array(itk.spacing(im)), np.array(itk.origin(im)),
            itk.array_from_matrix(im.GetDirection()))

def same(name, a, b, tol=1e-3, data=True):
    ga, gb = geom(a), geom(b)
    for label, x, y in zip(("size", "spacing", "origin", "direction"), ga, gb):
        check(f"{name} {label}", x.shape == y.shape and np.allclose(x, y, atol=tol), f"{x.tolist()} != {y.tolist()}")
    if data:
        x, y = itk.array_from_image(a), itk.array_from_image(b)
        check(f"{name} pixels", x.shape == y.shape and np.array_equal(x, y), f"{x.dtype}{x.shape} {y.dtype}{y.shape}")

def oblique(dtype, angles=(0.3, -0.2, 0.5), flip=False):
    rng = np.random.default_rng(3)
    a = rng.integers(0, 100, (4, 5, 6)).astype(dtype)
    im = itk.image_from_array(a)
    ax, ay, az = angles
    Rx = np.array([[1,0,0],[0,np.cos(ax),-np.sin(ax)],[0,np.sin(ax),np.cos(ax)]])
    Ry = np.array([[np.cos(ay),0,np.sin(ay)],[0,1,0],[-np.sin(ay),0,np.cos(ay)]])
    Rz = np.array([[np.cos(az),-np.sin(az),0],[np.sin(az),np.cos(az),0],[0,0,1]])
    R = Rz @ Rx @ Ry
    if flip: R = R @ np.diag([1, 1, -1])
    im.SetSpacing([0.7, 1.3, 2.5]); im.SetOrigin([-12.0, 33.0, 4.5])
    im.SetDirection(itk.matrix_from_array(R))
    return im

# 1. ITK writes, itk-rust reads and rewrites, ITK reads: nothing may change.
dtypes = [np.uint8, np.int16, np.uint16, np.int32, np.float32, np.float64]
for ext in ["nii", "nii.gz", "nrrd", "mha", "mhd"]:
    for i, dtype in enumerate(dtypes):
        for flip in (False, True):
            src = oblique(dtype, flip=flip)
            a = D / f"itk_{i}_{int(flip)}.{ext}"
            itk.imwrite(src, str(a), compression=(i % 2 == 0))
            for out_ext in ["nii.gz", "nrrd", "mha"]:
                b = D / f"rs_{i}_{int(flip)}_{ext.replace('.', '_')}.{out_ext}"
                try:
                    run("convert", a, b)
                    same(f"{dtype.__name__} flip={flip} {ext}->{out_ext}", itk.imread(str(a)), itk.imread(str(b)))
                except subprocess.CalledProcessError as e:
                    check(f"{dtype.__name__} {ext}->{out_ext}", False, e.stderr)

# 2D and 4D
for ext in ["nii.gz", "nrrd", "mha"]:
    two = itk.image_from_array(np.arange(20, dtype=np.int16).reshape(4, 5))
    two.SetSpacing([0.5, 2.0]); two.SetOrigin([3.0, -7.0])
    two.SetDirection(itk.matrix_from_array(np.array([[0.0, -1.0], [1.0, 0.0]])))
    four = itk.image_from_array(np.arange(120, dtype=np.int16).reshape(2, 3, 4, 5))
    four.SetSpacing([1, 2, 3, 4]); four.SetOrigin([1, 2, 3, 4])
    for label, src in (("2d", two), ("4d", four)):
        a, b = D / f"{label}.{ext}", D / f"{label}_rs.{ext}"
        itk.imwrite(src, str(a))
        try:
            run("convert", a, b)
            same(f"{label} {ext}", itk.imread(str(a)), itk.imread(str(b)))
        except subprocess.CalledProcessError as e:
            check(f"{label} {ext}", False, e.stderr)

# 2. DICOM written by itk-rust, read by ITK (GDCM), compared with our NIfTI of it.
run("fake", "chest-ct", D / "series", "--size", "40,40,12", "--dicom", "--seed", "5")
run("fake", "chest-ct", D / "chest.nii.gz", "--size", "40,40,12", "--seed", "5")
same("dicom ours->ITK", itk.imread(str(D / "chest.nii.gz")), itk.imread(str(D / "series")), tol=1e-3)
# DICOM read by itk-rust must match ITK reading the same series.
run("convert", D / "series", D / "from_series.nrrd")
same("dicom ours", itk.imread(str(D / "series")), itk.imread(str(D / "from_series.nrrd")))

# 3. Filters against ITK.
run("fake", "head-ct", D / "head.nrrd", "--size", "48,48,24", "--noise", "20")
head = itk.imread(str(D / "head.nrrd"))
run("filter", "median", D / "head.nrrd", D / "median.nrrd", "--radius", "1")
same("median", itk.median_image_filter(head, radius=1), itk.imread(str(D / "median.nrrd")))
run("filter", "threshold", D / "head.nrrd", D / "th.nrrd", "--lower", "0", "--upper", "100")
ref = itk.binary_threshold_image_filter(head, lower_threshold=0, upper_threshold=100, inside_value=1, outside_value=0,
                                        ttype=(type(head), itk.Image[itk.UC, 3]))
same("threshold", ref, itk.imread(str(D / "th.nrrd")))
run("filter", "gaussian", D / "head.nrrd", D / "gauss.nrrd", "--sigma", "3")
ref = itk.discrete_gaussian_image_filter(head.astype(itk.F), variance=9.0, maximum_kernel_width=64, use_image_spacing=True)
x, y = itk.array_from_image(ref), itk.array_from_image(itk.imread(str(D / "gauss.nrrd")))
inner = (slice(5, -5), slice(8, -8), slice(8, -8))
rel = np.abs(x - y)[inner].mean() / x.std()
check("gaussian close to ITK DiscreteGaussian", rel < 0.03, f"mean abs diff / sd = {rel:.4f}")
print(f"gaussian mean |diff|/sd vs ITK: {rel:.4f}")

# 4. Transform files, both directions, and resampling with them.
t = itk.AffineTransform[itk.D, 3].New()
t.SetCenter([3.0, -2.0, 5.0]); t.Rotate3D([0.2, 0.4, 1.0], 0.25); t.Translate([4.0, -6.0, 2.0])
w = itk.TransformFileWriterTemplate[itk.D].New(); w.SetFileName(str(D / "itk.tfm")); w.SetInput(t); w.Update()
moving = head.astype(itk.F); itk.imwrite(moving, str(D / "moving.nrrd"))
run("apply", "--reference", D / "moving.nrrd", "--transform", D / "itk.tfm", D / "moving.nrrd", D / "applied.nrrd")
ref = itk.resample_image_filter(moving, transform=t, use_reference_image=True, reference_image=moving)
x, y = itk.array_from_image(ref), itk.array_from_image(itk.imread(str(D / "applied.nrrd")))
check("apply ITK tfm equals ITK resample", np.allclose(x, y, atol=0.05), f"max diff {np.abs(x - y).max()}")

run("register", D / "moving.nrrd", D / "applied.nrrd", "--transform-out", D / "ours.tfm", "-o", D / "aligned.nrrd")
rd = itk.TransformFileReaderTemplate[itk.D].New(); rd.SetFileName(str(D / "ours.tfm")); rd.Update()
ours = itk.down_cast(rd.GetTransformList()[0]) if hasattr(itk, "down_cast") else rd.GetTransformList()[0]
ours = itk.AffineTransform[itk.D, 3].cast(ours)
applied = itk.imread(str(D / "applied.nrrd"))
ref = itk.resample_image_filter(applied, transform=ours, use_reference_image=True, reference_image=moving)
x, y = itk.array_from_image(ref), itk.array_from_image(itk.imread(str(D / "aligned.nrrd")))
check("ITK reads our tfm and gets our result", np.allclose(x, y, atol=0.05), f"max diff {np.abs(x - y).max()}")
# The registration should invert the applied motion.
for p in ([0.0, 0.0, 0.0], [40.0, 30.0, 10.0], [-30.0, -50.0, -20.0]):
    back = np.array(t.TransformPoint(ours.TransformPoint(p)))
    print("registration residual (mm):", round(float(np.linalg.norm(back - np.array(p))), 3))
    check("registration inverts the ITK motion", np.linalg.norm(back - np.array(p)) < 1.0, f"{p} -> {back}")

print(f"passed {passes}, failed {len(fails)}")
for f in fails[:40]: print("FAIL", f)
sys.exit(1 if fails else 0)
