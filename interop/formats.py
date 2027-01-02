"""Exchanges the formats of itk-io/src/formats with the reference ITK.

    python formats.py target/release/examples/run_formats WORKDIR

Every format is checked both ways: ITK writes and itk-rust reads, and itk-rust
writes and ITK reads. Hand-made files cover the variants ITK does not write.
"""
import pathlib
import struct
import subprocess
import sys

import numpy as np
import itk

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import Check  # noqa: E402

c = Check(seed=7)


def native(path):
    """ITK's reading of a file, in the file's own type and dimension."""
    return itk.imread(str(path))


def nrrd_i8(array, spacing, origin):
    """An int8 NRRD, which the ITK wheel cannot write."""
    p = c.path()
    n = array.ndim
    axes = " ".join("(" + ",".join(str(float(spacing[a]) if a == b else 0.0) for b in range(n)) + ")" for a in range(n))
    head = (f"NRRD0004\ntype: int8\ndimension: {n}\nspace dimension: {n}\nsizes: {' '.join(map(str, array.shape[::-1]))}\n"
            f"space directions: {axes}\nencoding: raw\nspace origin: ({','.join(str(float(v)) for v in origin)})\n\n")
    p.write_bytes(head.encode() + array.tobytes())
    return p


def file(suffix):
    return c.path().with_suffix(suffix)


def read_ours(name, path, want=None, tol=0.0, tag=""):
    """itk-rust reads path; compared with want, else with ITK's reading."""
    got = c.run(name, "convert", [path], )
    if got is None:
        return None
    c.compare(name, got[0], native(path) if want is None else want, tol=tol, tag=tag or path.name)
    return got[0]


def write_ours(name, image_path, path, **options):
    """itk-rust writes image_path to path; returns what it reads back."""
    got = c.run(name, "write", [image_path], to=path, **options)
    return None if got is None else got[0]


def check_i8(name, suffix, array, shape=None):
    """itk-rust writes int8 pixels and reads them back; ITK reads both as short."""
    ours, back = file(suffix), c.path()
    done = subprocess.run([c.runner, "write", str(back), str(nrrd_i8(array, [2, 3], [4, 5])), "--to", str(ours)], capture_output=True, text=True)
    c.expect(name, done.returncode == 0, done.stderr)
    if done.returncode == 0:
        want = array.astype(np.int16).reshape(shape or array.shape)
        c.compare(name, itk.imread(str(ours), itk.SS), want)
        c.compare(name, itk.imread(str(back), itk.SS), want)


def refused(name, operation, inputs, needle="", **options):
    """The runner must fail, and say why."""
    args = [c.runner, operation, str(c.path()), *map(str, inputs)]
    for key, value in options.items():
        args += ["--" + key, str(value)]
    done = subprocess.run(args, capture_output=True, text=True)
    c.expect(name, done.returncode == 1 and needle in done.stderr, (inputs, options, done.returncode, done.stderr.strip()[:200]))


def identity(n):
    return np.eye(n)


def oblique(n):
    d = np.eye(n)
    s, co = np.sin(0.3), np.cos(0.3)
    d[:2, :2] = [[co, -s], [s, co]]
    return d


def exchange(name, suffix, dtype, size, itk_writes=True, we_write=True, spacing=None, origin=None, direction=None, reading=None, **options):
    """Both directions for one pixel type and size."""
    n = len(size)
    reading = reading or native
    direction = identity(n) if direction is None else direction
    source = c.image(dtype, size, spacing=spacing, origin=origin, direction=direction)
    source_path = c.path(source)
    tag = f"{suffix} {dtype.__name__} {size}"
    if itk_writes:
        theirs = file(suffix)
        itk.imwrite(source, str(theirs))
        read_ours(name + " ITK to Rust", theirs, want=reading(theirs), tag=tag)
    if we_write:
        ours = file(suffix)
        back = write_ours(name + " Rust to ITK", source_path, ours, **options)
        if back is None:
            return
        seen = reading(ours)
        # What ITK reads is what we read back ...
        c.compare(name + " Rust and ITK agree", back, seen, tag=tag)
        # ... and holds the pixels that were written.
        c.compare(name + " pixels kept", seen, itk.array_from_image(source).reshape(itk.array_from_image(seen).shape), tag=tag)
        return seen, source


def kept(name, result, geometry=True, tag=""):
    """The geometry survived: sizes, spacing, and origin of the written axes."""
    if result is None:
        return
    seen, source = result
    n = source.GetImageDimension()
    ok = np.allclose(list(seen.GetSpacing())[:n], list(source.GetSpacing()), atol=1e-5)
    ok = ok and np.allclose(list(seen.GetOrigin())[:n], list(source.GetOrigin()), atol=1e-5)
    c.expect(name + " geometry kept", ok or not geometry, (tag, list(seen.GetSpacing()), list(source.GetSpacing()), list(seen.GetOrigin()), list(source.GetOrigin())))


SIZE2, SIZE3, SIZE4 = [13, 7], [11, 6, 5], [5, 4, 3, 2]
ALL = [np.uint8, np.int16, np.uint16, np.uint32, np.int32, np.float32, np.float64]

# Legacy VTK.
for dtype in ALL:
    for size in [SIZE2, SIZE3]:
        kept("vtk", exchange("vtk", ".vtk", dtype, size), tag=(dtype, size))
for size in [SIZE2, SIZE3]:
    p = c.path(c.image(np.int16, size, direction=oblique(len(size))))
    refused("vtk oblique", "write", [p], "direction", to=file(".vtk"))
refused("vtk 4D", "write", [c.path(c.image(np.uint8, SIZE4, direction=identity(4)))], "2D or 3D", to=file(".vtk"))
small = np.array([[-128, -1, 0], [1, 2, 127]], np.int8)
check_i8("vtk int8", ".vtk", small)
for dtype, vtk_name in [(np.int16, "short"), (np.float32, "float"), (np.uint8, "unsigned_char"), (np.float64, "double"), (np.uint32, "unsigned_int")]:
    values = c.rng.integers(0, 200, 24).astype(dtype)
    if dtype in (np.float32, np.float64):
        values = (values / 7).astype(dtype)
    text = " ".join(str(v) for v in values)
    head = f"# vtk DataFile Version 2.0\nmade by hand\nASCII\nDATASET STRUCTURED_POINTS\nDIMENSIONS 4 3 2\nASPECT_RATIO -2 3 4\nORIGIN 5 6 7\nPOINT_DATA 24\nSCALARS s {vtk_name}\n"
    p = file(".vtk")
    p.write_text(head + "LOOKUP_TABLE default\n" + text + "\n")
    # A negative spacing is a reversed axis.
    read_ours("vtk ASCII", p, tol=1e-6, tag=vtk_name)
    p = file(".vtk")
    p.write_text(head + text + "\n")
    read_ours("vtk without LOOKUP_TABLE", p, tol=1e-6, tag=vtk_name)
# A slice placed in z keeps its third axis; ITK drops it.
source = c.image(np.int16, [6, 5, 1], spacing=[1.5, 2, 3], origin=[1, 2, 3], direction=identity(3))
ours = file(".vtk")
back = write_ours("vtk placed slice", c.path(source), ours)
if back is not None:
    c.compare("vtk placed slice", back, source)
    seen = native(ours)
    c.expect("vtk placed slice in ITK", tuple(itk.size(seen)) == (6, 5), tuple(itk.size(seen)))

# MRC. ITK reads a 2D image as one slice.
for dtype in [np.uint8, np.int16, np.uint16, np.float32]:
    for size in [SIZE2, SIZE3]:
        for suffix in [".mrc", ".rec"]:
            kept("mrc", exchange("mrc", suffix, dtype, size), tag=(dtype, size))
for dtype in [np.int32, np.uint32, np.float64]:
    refused("mrc type", "write", [c.path(c.image(dtype, SIZE3, direction=identity(3)))], "MRC holds", to=file(".mrc"))
refused("mrc oblique", "write", [c.path(c.image(np.int16, SIZE3, direction=oblique(3)))], "direction", to=file(".mrc"))


def mrc(mode, data, size=(3, 2, 2), endian="<", stamp=b"\x44\x44\0\0", extended=b"", grid=None, cell=None, origin=(0, 0, 0), start=(0, 0, 0), axes=(1, 2, 3)):
    h = bytearray(1024)
    grid = grid or size
    cell = cell or (grid[0] * 1.5, grid[1] * 2.0, grid[2] * 0.5)
    struct.pack_into(endian + "10i6f3i", h, 0, *size, mode, *start, *grid, *cell, 90, 90, 90, *axes)
    struct.pack_into(endian + "i", h, 92, len(extended))
    struct.pack_into(endian + "3f", h, 196, *origin)
    h[208:216] = b"MAP " + stamp
    p = file(".mrc")
    p.write_bytes(bytes(h) + extended + data)
    return p


shorts = [1, -2, 3, 400, -500, 6, 7, 8, 9, 10, 11, 12]
read_ours("mrc big-endian", mrc(1, struct.pack(">12h", *shorts), endian=">", stamp=b"\x11\x11\0\0", origin=(4, -5, 6)))
read_ours("mrc no stamp", mrc(1, struct.pack(">12h", *shorts), endian=">", stamp=b"\0\0\0\0"))
read_ours("mrc extended header", mrc(1, struct.pack("<12h", *shorts), extended=bytes(range(80))))
read_ours("mrc grid", mrc(2, struct.pack("<12f", *shorts), grid=(6, 4, 8), cell=(9, 8, 4)))
read_ours("mrc mode 0", mrc(0, bytes(range(120, 132))))
# ITK ignores these, and so places the pixels wrongly; they are refused.
refused("mrc start", "convert", [mrc(1, bytes(24), start=(1, 0, 0))], "nxstart")
refused("mrc axis order", "convert", [mrc(1, bytes(24), axes=(2, 1, 3))], "axis order")
# ITK returns zeros for a short file.
refused("mrc truncated", "convert", [mrc(1, bytes(23))], "truncated")

# GIPL. ITK reads a 2D image as one slice.
for dtype in [np.uint8, np.int16, np.uint16, np.float32, np.float64]:
    for size in [SIZE2, SIZE3, SIZE4]:
        for suffix in [".gipl", ".gipl.gz"]:
            kept("gipl", exchange("gipl", suffix, dtype, size), tag=(dtype, size))
for dtype in [np.int32, np.uint32]:
    refused("gipl type", "write", [c.path(c.image(dtype, SIZE3, direction=identity(3)))], "cast", to=file(".gipl"))
refused("gipl oblique", "write", [c.path(c.image(np.int16, SIZE3, direction=oblique(3)))], "direction", to=file(".gipl"))
check_i8("gipl int8", ".gipl", small, shape=(1, 2, 3))


def gipl(code, data, dims=(3, 2, 2, 1), spacing=(1.5, 2, 0.5, 1), origin=(1, 2, 3, 0), magic=0xefffe9b0):
    h = bytearray(256)
    struct.pack_into(">4HH4f", h, 0, *dims, code, *spacing)
    struct.pack_into(">4d", h, 204, *origin)
    struct.pack_into(">I", h, 252, magic)
    p = file(".gipl")
    p.write_bytes(bytes(h) + data)
    return p


read_ours("gipl old magic", gipl(15, struct.pack(">12h", *shorts), magic=719555000))
read_ours("gipl binary", gipl(1, bytes([0, 1] * 6)))
read_ours("gipl negative spacing", gipl(15, struct.pack(">12h", *shorts), spacing=(-1.5, 2, -0.5, 1)))
read_ours("gipl no third axis", gipl(15, struct.pack(">6h", *shorts[:6]), dims=(3, 2, 0, 0)))
read_ours("gipl one slice, time", gipl(15, struct.pack(">12h", *shorts), dims=(3, 2, 1, 2), spacing=(1, 2, 3, 4), origin=(1, 2, 3, 4)))
refused("gipl truncated", "convert", [gipl(15, bytes(23))], "truncated")

# BMP: gray levels, no geometry.
def as_uchar(path):
    """ITK expands a palette to RGB; read into a gray image it is its level."""
    return itk.imread(str(path), itk.UC)


for size in [SIZE2, [4, 3], [1, 1], [255, 2]]:
    exchange("bmp", ".bmp", np.uint8, size, reading=as_uchar)
refused("bmp type", "write", [c.path(c.image(np.int16, SIZE2, direction=identity(2)))], "u8", to=file(".bmp"))
refused("bmp 3D", "write", [c.path(c.image(np.uint8, SIZE3, direction=identity(3)))], "2D", to=file(".bmp"))


def bmp(data, width=5, height=3, depth=8, compression=0, palette=None, header=40):
    palette = palette if palette is not None else [(255 - v,) * 3 for v in range(256)]
    table = b"".join(bytes(entry) + (b"" if header == 12 else b"\0") for entry in palette)
    if header == 12:
        info = struct.pack("<IHHHH", 12, width, height, 1, depth)
    else:
        info = struct.pack("<IiiHHIIiiII", header, width, height, 1, depth, compression, len(data), 0, 0, len(palette), 0) + bytes(header - 40)
    offset = 14 + header + len(table)
    p = file(".bmp")
    p.write_bytes(b"BM" + struct.pack("<IHHI", offset + len(data), 0, 0, offset) + info + table + data)
    return p


def rows(width, height):
    return b"".join(bytes((10 * y + x) % 256 for x in range(width)) + bytes(-width % 4) for y in range(height))


for label, p in [("palette", bmp(rows(5, 3))), ("top down", bmp(rows(5, 3), height=-3))]:
    read_ours("bmp " + label, p, want=as_uchar(p))
rle = bytes([5, 7, 0, 0, 0, 3, 1, 2, 3, 0, 2, 9, 0, 0, 0, 2, 1, 0, 3, 4, 0, 1])
p = bmp(rle, compression=1)
# Top row first: palette index v is gray 255 - v. The data skips the first and
# last pixels of the top row; they are 0 here, and unset in ITK.
want = np.array([[0, 251, 251, 251, 0], [254, 253, 252, 246, 246], [248] * 5], np.uint8)
got = read_ours("bmp run length", p, want=want)
if got is not None:
    c.compare("bmp run length where ITK sets it", got, as_uchar(p), region=want != 0, geometry=False, tag=p.name)
# ITK reads the palette of the later headers from the wrong place, and gives
# zeros; the gray levels here are those of the palette.
for header in [12, 108, 124]:
    p = bmp(rows(5, 3), header=header)
    want = np.array([[255 - (10 * y + x) for x in range(5)] for y in (2, 1, 0)], np.uint8)
    read_ours(f"bmp header {header}", p, want=want)
refused("bmp color palette", "convert", [bmp(rows(5, 3), palette=[(v, 0, 0) for v in range(256)])], "color")
refused("bmp rgb", "convert", [bmp(bytes(48), depth=24, palette=[])], "multi-component")
refused("bmp truncated", "convert", [bmp(rows(5, 3)[:-4])], "truncated")

# Bio-Rad records one spacing and no origin.
for dtype in [np.uint8, np.uint16]:
    for size in [SIZE2, SIZE3]:
        spacing = [0.375] * len(size)
        # ITK writes 16-bit pixels byte-swapped, and reads them little-endian:
        # the comparison is with its reading of its own file.
        kept("pic", exchange("pic", ".pic", dtype, size, spacing=spacing, origin=[0] * len(size)), tag=(dtype, size))
refused("pic anisotropic", "write", [c.path(c.image(np.uint8, SIZE2, spacing=[1, 2], origin=[0, 0], direction=identity(2)))], "one spacing", to=file(".pic"))
refused("pic type", "write", [c.path(c.image(np.int16, SIZE2, direction=identity(2)))], "u8 or u16", to=file(".pic"))


def pic(data, size=(3, 2, 2), byte=1, lens=60, mag=1.5, notes=()):
    h = bytearray(76)
    struct.pack_into("<3H2H", h, 0, *size, 0, 255)
    struct.pack_into("<i", h, 10, 1 if notes else 0)
    struct.pack_into("<H", h, 14, byte)
    struct.pack_into("<H", h, 54, 12345)
    struct.pack_into("<hf", h, 64, lens, mag)
    tail = b""
    for i, text in enumerate(notes):
        note = bytearray(96)
        struct.pack_into("<hihhhhh", note, 0, 1, int(i + 1 < len(notes)), 0, 1, 20, 0, 0)
        note[16:16 + len(text)] = text.encode()
        tail += bytes(note)
    p = file(".pic")
    p.write_bytes(bytes(h) + data + tail)
    return p


read_ours("pic lens and magnification", pic(bytes(range(12))))
read_ours("pic 16-bit", pic(struct.pack("<12H", *range(1000, 1012)), byte=0))
read_ours("pic other notes", pic(bytes(range(12)), notes=["a remark", "another"]))
refused("pic axis notes", "convert", [pic(bytes(range(12)), notes=["AXIS_2 001 0.0 0.25 um"])], "calibration")
refused("pic truncated", "convert", [pic(bytes(11))], "truncated")

# Stimulate.
for dtype in [np.int16, np.float32]:
    for size in [SIZE2, SIZE3, SIZE4]:
        kept("spr", exchange("spr", ".spr", dtype, size), tag=(dtype, size))
for size in [SIZE2, SIZE3, SIZE4]:
    # ITK writes int32 as 32-bit LWORD but reads LWORD as 16 bit: compare
    # with the pixels written instead of ITK's reading.
    source = c.image(np.int32, size, direction=identity(len(size)))
    theirs = file(".spr")
    itk.imwrite(source, str(theirs))
    read_ours("spr int32 from ITK", theirs, want=source)
for dtype in [np.uint8, np.uint16, np.uint32, np.int32, np.float64]:
    refused("spr type", "write", [c.path(c.image(dtype, SIZE2, direction=identity(2)))], "cast", to=file(".spr"))
refused("spr oblique", "write", [c.path(c.image(np.int16, SIZE3, direction=oblique(3)))], "direction", to=file(".spr"))
check_i8("spr int8", ".spr", small)


def spr(text, data):
    p = file(".spr")
    p.write_text(text)
    p.with_suffix(".sdt").write_bytes(data)
    return p


words = struct.pack(">12h", *shorts)
head = "numDim: 3\ndim: 3 2 2\ndataType: WORD\n"
for label, extra in [("bare", ""), ("interval", "interval: 2 3 4\n"), ("fov", "fov: 12 10 8\n"), ("fov and interval", "fov: 12 10 8\ninterval: 2 3 4\n"),
                     ("fov and origin", "fov: 12 10 8\norigin: 1 2 3\n"), ("mirrored", "interval: -2 3 4\norigin: 1 2 3\n"), ("big-endian", "endian: ieee-be\n")]:
    read_ours("spr " + label, spr(head + extra, words))
refused("spr little-endian", "convert", [spr(head + "endian: ieee-le\n", words)], "little-endian")
refused("spr escape", "convert", [spr(head + "stimFileName: ../other.sdt\n", words)], "relative path")
refused("spr truncated", "convert", [spr(head, words[:-1])], "truncated")

# NIfTI header and image pairs, oblique and mirrored.
for suffix in [".hdr", ".img", ".hdr.gz", ".img.gz"]:
    for dtype in ALL:
        for size in [SIZE2, SIZE3, SIZE4]:
            if suffix != ".hdr" and dtype not in (np.int16, np.float32):
                continue
            n = len(size)
            for direction in [identity(n), oblique(n)]:
                if n == 2 and direction[0, 1] != 0 and suffix != ".hdr":
                    continue
                spacing = c.rng.uniform(0.4, 3, n)
                origin = c.rng.uniform(-50, 50, n)
                result = exchange("nifti pair", suffix, dtype, size, spacing=spacing, origin=origin, direction=direction)
                if result is not None:
                    seen, source = result
                    c.compare("nifti pair geometry", seen, source, tag=(suffix, dtype.__name__, size))
mirrored = identity(3)
mirrored[0, 0] = -1
exchange("nifti pair mirrored", ".hdr", np.int16, SIZE3, direction=mirrored)
analyze = file(".hdr")
itk.imwrite(c.image(np.int16, SIZE3, direction=identity(3)), str(analyze))
raw = bytearray(analyze.read_bytes())
raw[344:348] = bytes(4)
analyze.write_bytes(raw)
refused("analyze", "convert", [analyze], "Analyze")

# Image series.
def series_reader(files, dimension=3, pixel=itk.SS):
    reader = itk.ImageSeriesReader[itk.Image[pixel, dimension]].New()
    reader.SetFileNames([str(f) for f in files])
    reader.Update()
    return reader.GetOutput()


def slices(suffix, directory, n=4, direction=None, step=2.5, dtype=np.int16, places=None):
    """One-slice files written by ITK, stacked along their third axis."""
    direction = identity(3) if direction is None else direction
    files = []
    for i in range(n):
        at = i * step if places is None else places[i]
        origin = np.array([3.0, -4.0, 5.0]) + direction[:, 2] * at
        image = c.image(dtype, [7, 5, 1], spacing=[0.5, 0.75, 2.0], origin=origin, direction=direction)
        files.append(c.dir / f"{directory}_{i}{suffix}")
        itk.imwrite(image, str(files[-1]))
    return files


def series_read(name, files, **options):
    got = c.run(name, "series-read", files)
    if got is not None:
        c.compare(name, got[0], series_reader(files), tag=str(files[0].name))


tilted = np.array([[1, 0, 0], [0, np.cos(0.3), -np.sin(0.3)], [0, np.sin(0.3), np.cos(0.3)]])
for suffix in [".mha", ".nrrd", ".nii", ".gipl"]:
    series_read("series", slices(suffix, "s" + suffix[1:]))
series_read("series reversed", slices(".mha", "rev", step=-3.0))
series_read("series one place", slices(".mha", "same", step=0.0))
series_read("series oblique", slices(".mha", "obl", direction=tilted))
series_read("series single", slices(".mha", "one", n=1))
for suffix in [".mha", ".png"]:
    files = []
    for i in range(3):
        image = c.image(np.uint8, [7, 5], spacing=[0.5, 0.75], origin=[3, -4], direction=identity(2))
        files.append(c.dir / f"flat_{i}{suffix}")
        itk.imwrite(image, str(files[-1]))
    got = c.run("series 2D files", "series-read", files)
    if got is not None:
        theirs = series_reader(files, pixel=itk.UC)
        c.compare("series 2D files", got[0], theirs, tag=suffix)
# ITK warns and averages the gaps, or keeps an identity direction: both misplace
# pixels, so they are refused.
refused("series uneven", "series-read", slices(".mha", "uneven", places=[0, 1, 5, 6]), "uneven")
sheared = []
for i in range(3):
    sheared.append(c.dir / f"shear_{i}.mha")
    itk.imwrite(c.image(np.int16, [7, 5, 1], spacing=[1, 1, 1], origin=[i, 0, 2 * i], direction=identity(3)), str(sheared[-1]))
refused("series sheared", "series-read", sheared, "sheared")

# ITK's series writer: 2D files.
for suffix in [".mha", ".nrrd", ".png"]:
    dtype, pixel = (np.uint8, itk.UC) if suffix == ".png" else (np.int16, itk.SS)
    volume = c.image(dtype, SIZE3, direction=identity(3))
    files = [c.dir / f"itkw_{suffix[1:]}_{i}{suffix}" for i in range(SIZE3[2])]
    writer = itk.ImageSeriesWriter[itk.Image[pixel, 3], itk.Image[pixel, 2]].New()
    writer.SetInput(volume)
    writer.SetFileNames([str(f) for f in files])
    writer.Update()
    got = c.run("series from ITK writer", "series-read", files)
    if got is not None:
        theirs = series_reader(files, pixel=pixel)
        c.compare("series from ITK writer", got[0], theirs, tag=suffix)

# Ours: slices keep their places, so ITK restores the volume.
for suffix in [".mha", ".nrrd", ".nii.gz", ".gipl", ".mrc", ".png", ".bmp", ".vtk"]:
    flat = suffix in (".png", ".bmp")
    straight = suffix in (".gipl", ".mrc", ".png", ".bmp", ".vtk")
    dtype, pixel = (np.uint8, itk.UC) if flat else (np.int16, itk.SS)
    volume = c.image(dtype, SIZE3, direction=identity(3) if straight else tilted)
    pattern = str(c.dir / f"ours_{suffix[1:].replace('.', '_')}_%02d{suffix}")
    got = c.run("series write", "series-write", [c.path(volume)], format=pattern)
    if got is None:
        continue
    files = [pattern % i for i in range(SIZE3[2])]
    if flat:
        c.compare("series write", got[0], itk.array_from_image(volume), tag=suffix)
        c.compare("series write in ITK", got[0], itk.array_from_image(series_reader(files, pixel=pixel)), tag=suffix)
    else:
        c.compare("series write", got[0], volume, tol=0, tag=suffix)
        # ITK reads a legacy VTK slice as 2D, and so loses where it was.
        if suffix == ".vtk":
            c.compare("series write in ITK", series_reader(files, pixel=pixel), itk.array_from_image(volume), tag=suffix)
        else:
            c.compare("series write in ITK", series_reader(files, pixel=pixel), volume, tag=suffix)
four = c.image(np.int16, SIZE4, spacing=[1, 2, 3, 1], origin=[1, 2, 3, 0], direction=identity(4))
pattern = str(c.dir / "four_%d.mha")
got = c.run("series 4D", "series-write", [c.path(four)], format=pattern)
if got is not None:
    c.compare("series 4D", got[0], four)
    c.compare("series 4D in ITK", series_reader([pattern % i for i in range(SIZE4[3])], dimension=4), four)

# NumericSeriesFileNames.
for pattern, start, end, step in [("a_%03d.png", 2, 11, 3), ("x%5dy", 7, 12, 1), ("%i", 0, 3, 1), ("%-4d|", 5, 5, 1), ("%+d", 7, 9, 2), ("100%%_%d", 9, 11, 1), ("%02u.mha", 8, 12, 1), ("% 4d", 1, 2, 1)]:
    names = itk.NumericSeriesFileNames.New()
    names.SetSeriesFormat(pattern)
    names.SetStartIndex(start)
    names.SetEndIndex(end)
    names.SetIncrementIndex(step)
    done = subprocess.run([c.runner, "series-names", "-", "--format", pattern, "--start", str(start), "--end", str(end), "--increment", str(step)], capture_output=True, text=True)
    c.expect("numeric names", done.stdout.splitlines() == list(names.GetFileNames()), (pattern, done.stdout, list(names.GetFileNames()), done.stderr))

# Transform files.
def make(name, dimension, parameters=None, fixed=None):
    cls = getattr(itk, name)
    t = (cls[itk.D, dimension] if name in PER_DIMENSION else cls[itk.D]).New()
    if fixed is not None:
        f = t.GetFixedParameters()
        for i, v in enumerate(fixed):
            f.SetElement(i, float(v))
        t.SetFixedParameters(f)
    p = t.GetParameters()
    if parameters is None:
        parameters = c.rng.uniform(-0.4, 0.4, p.Size())
    for i, v in enumerate(parameters):
        p.SetElement(i, float(v))
    t.SetParameters(p)
    return t


PER_DIMENSION = ["AffineTransform", "TranslationTransform", "ScaleTransform", "ScaleLogarithmicTransform", "IdentityTransform",
                 "CenteredAffineTransform", "FixedCenterOfRotationAffineTransform", "ScalableAffineTransform", "CompositeTransform"]


def evaluate(path, points, copy=False):
    """The runner's map of the file at path, applied to points."""
    done = subprocess.run([c.runner, "transform", "-", str(path)], capture_output=True, text=True)
    if done.returncode != 0:
        c.expect("transform read", False, (path.name, done.stderr))
        return None
    words = done.stdout.split()
    n = int(words[0])
    values = np.array([float(w) for w in words[1:]])
    return points @ values[: n * n].reshape(n, n).T + values[n * n:]


def transform_case(name, transform, dimension, extension):
    label = f"{name} {dimension}D {extension}"
    points = c.rng.uniform(-30, 30, (6, dimension))
    want = np.array([list(transform.TransformPoint([float(v) for v in p])) for p in points])
    theirs = file(extension)
    itk.transformwrite([transform], str(theirs))
    got = evaluate(theirs, points)
    if got is None:
        return
    c.expect("transform " + name, np.allclose(got, want, atol=1e-7), (label, np.abs(got - want).max()))
    # What the runner writes, ITK reads as the same map. ITK's factory does not
    # know some classes that it writes, and so cannot read even its own files.
    if name == "Rigid3DTransform" or (dimension == 2 and name in ("ScaleLogarithmicTransform", "ScalableAffineTransform", "FixedCenterOfRotationAffineTransform")):
        return
    for other in [".tfm", ".mat"]:
        ours = file(other)
        done = subprocess.run([c.runner, "transform", "-", str(theirs), "--to", str(ours)], capture_output=True, text=True)
        c.expect("transform write", done.returncode == 0, (label, other, done.stderr))
        if done.returncode == 0:
            back = itk.transformread(str(ours))[0]
            seen = np.array([list(back.TransformPoint([float(v) for v in p])) for p in points])
            c.expect("transform write", back.GetNameOfClass() == transform.GetNameOfClass() and np.allclose(seen, want, atol=1e-7), (label, other, np.abs(seen - want).max()))


centre = {2: [3.0, -2.0], 3: [3.0, -2.0, 5.0]}
for extension in [".tfm", ".mat", ".txt"]:
    for dimension in [2, 3]:
        for name in ["AffineTransform", "TranslationTransform", "ScaleTransform", "ScaleLogarithmicTransform", "IdentityTransform",
                     "CenteredAffineTransform", "FixedCenterOfRotationAffineTransform", "ScalableAffineTransform"]:
            fixed = None if name in ("TranslationTransform", "IdentityTransform") else centre[dimension]
            parameters = [] if name == "IdentityTransform" else None
            transform_case(name, make(name, dimension, parameters, fixed), dimension, extension)
    for name in ["Euler2DTransform", "Rigid2DTransform", "Similarity2DTransform"]:
        transform_case(name, make(name, 2, fixed=centre[2]), 2, extension)
    for name in ["CenteredRigid2DTransform", "CenteredSimilarity2DTransform"]:
        transform_case(name, make(name, 2), 2, extension)
    for name in ["Euler3DTransform", "VersorTransform", "VersorRigid3DTransform", "Similarity3DTransform", "ScaleVersor3DTransform",
                 "ScaleSkewVersor3DTransform", "ComposeScaleSkewVersor3DTransform", "QuaternionRigidTransform"]:
        transform_case(name, make(name, 3, fixed=centre[3]), 3, extension)
    transform_case("Euler3DTransform", make("Euler3DTransform", 3, fixed=centre[3] + [1.0]), 3, extension)
    transform_case("CenteredEuler3DTransform", make("CenteredEuler3DTransform", 3), 3, extension)
    turn = [0, -1, 0, 1, 0, 0, 0, 0, 1, 2, 3, 4]
    transform_case("Rigid3DTransform", make("Rigid3DTransform", 3, turn, centre[3]), 3, extension)

# A composite applies its last transform first.
composite = itk.CompositeTransform[itk.D, 3].New()
for part in [make("Euler3DTransform", 3, fixed=centre[3]), make("AffineTransform", 3, [1.1, 0.2, 0, 0, 0.9, 0.1, 0.3, 0, 1, 4, 5, 6], [1, 2, 3]),
             make("TranslationTransform", 3, [7, -8, 9])]:
    composite.AddTransform(part)
points = c.rng.uniform(-30, 30, (6, 3))
want = np.array([list(composite.TransformPoint([float(v) for v in p])) for p in points])
theirs = file(".tfm")
itk.transformwrite([composite], str(theirs))
got = evaluate(theirs, points)
c.expect("composite", got is not None and np.allclose(got, want, atol=1e-7), "read")
ours = file(".tfm")
done = subprocess.run([c.runner, "transform", "-", str(theirs), "--to", str(ours)], capture_output=True, text=True)
c.expect("composite", done.returncode == 0, done.stderr)
back = itk.transformread(str(ours))[0]
seen = np.array([list(back.TransformPoint([float(v) for v in p])) for p in points])
c.expect("composite", np.allclose(seen, want, atol=1e-7), "write")
# ITK writes a composite to .mat without its parts, and cannot read it back.
refused("composite mat", "transform", [theirs], "MATLAB", to=file(".mat"))

# A B-spline is carried, not evaluated.
spline = itk.BSplineTransform[itk.D, 2, 3].New()
p = spline.GetParameters()
for i in range(p.Size()):
    p.SetElement(i, float(c.rng.uniform(-2, 2)))
spline.SetParameters(p)
points = c.rng.uniform(0, 1, (6, 2))
want = np.array([list(spline.TransformPoint([float(v) for v in p])) for p in points])
for extension in [".tfm", ".mat"]:
    theirs, ours = file(extension), file(extension)
    itk.transformwrite([spline], str(theirs))
    done = subprocess.run([c.runner, "transform", "-", str(theirs), "--to", str(ours), "--copy", "true"], capture_output=True, text=True)
    c.expect("b-spline copy", done.returncode == 0, done.stderr)
    if done.returncode == 0:
        back = itk.transformread(str(ours))[0]
        seen = np.array([list(back.TransformPoint([float(v) for v in p])) for p in points])
        c.expect("b-spline copy", np.allclose(seen, want, atol=1e-7), (extension, np.abs(seen - want).max()))
    refused("b-spline evaluate", "transform", [theirs], "not a linear transform")

# NRRD with its data in a file beside the header, both ways.
for dtype in ALL:
    for size in [SIZE2, SIZE3, SIZE4]:
        for compress in [False, True]:
            source = c.image(dtype, size, direction=oblique(len(size)))
            source_path = c.path(source)
            ours = file(".nhdr")
            options = {"compress": "true"} if compress else {}
            back = write_ours("nhdr", source_path, ours, **options)
            if back is not None:
                c.compare("nhdr", native(ours), source, tag=(dtype.__name__, size, compress))
            theirs = file(".nhdr")
            itk.imwrite(source, str(theirs), compression=compress)
            read_ours("nhdr from ITK", theirs, want=source)

c.finish()
