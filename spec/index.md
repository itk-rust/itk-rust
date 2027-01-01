# Specification

## Model

- An image has 1 to 4 axes of scalar pixels: `u8 i8 u16 i16 u32 i32 f32 f64`.
- Index 0 varies fastest in memory.
- `point = origin + direction * (spacing * index)`, millimetres, LPS.
  `origin` is the centre of pixel zero. `direction` is row-major; column *c* is
  the direction of axis *c*, and it must be invertible.
- Two images share a grid when sizes match and spacing, origin, and direction
  agree within tolerance. Pixelwise operations require a shared grid.
- Conversion to an integer type rounds to nearest, saturates, and maps NaN to 0.

## Input

- Never allocate from a header's declared size before data arrives, except
  within a fixed bound. Never inflate more than the header declares.
- Text headers are limited to 64 KiB.
- A detached data file must be a relative path with no `..`. (ITK allows any
  path; this is deliberately stricter.)
- Refuse, with an error, anything that cannot be represented exactly:
  multi-component pixels, split data files, text or skipped data where
  unsupported.
- Writes go to a temporary neighbour and are renamed into place.

## Formats

- NIfTI-1 single file. `sform` is used if its code is positive, else `qform`,
  else spacing alone. RAS is converted to LPS. Metres and micrometres become
  millimetres. `scl_slope`/`scl_inter` are applied. A 2D file tilted out of
  plane is read as a one-slice 3D image.
- NRRD: raw, gzip, and ASCII encodings; LPS, RAS, and LAS spaces.
- MetaImage: `.mha` and `.mhd`; `TransformMatrix` lists axis directions one
  after another.
- PNG: 2D grayscale, 8 or 16 bit; no geometry.

## DICOM

- Native (uncompressed) transfer syntaxes, monochrome, classic single or
  multi-frame. Enhanced multi-frame is refused.
- Rescale slope and intercept are applied; integral results use the smallest of
  `i16`, `u16`, `i32` that fits, otherwise `f32`.
- A series is ordered along the slice normal. Missing, duplicated, unevenly
  spaced, or gantry-tilted slices are errors, as is an ambiguous series choice.
- Written files are Secondary Capture, for test data only.

## Command line

- With no arguments, print the same text as `--help` and exit 0.
- A command that fails exits non-zero and says why on standard error.

## Processing

- Neighbourhoods repeat the edge pixel past the border.
- `sigma` for Gaussian smoothing is in millimetres.
- A resampling transform maps output points to input points.
- Interpolators treat points within half a pixel of the edge as inside.
- Binary erosion treats outside the image as foreground; dilation as
  background.
- Otsu marks the class **above** the threshold (ITK marks the other by default).
- Connected components are labelled from largest to smallest.
- Rigid 3D rotation composes as `Rz * Rx * Ry`, about the fixed image centre.

## Synthetic data

- Equal arguments and seed give equal output.
- DICOM UIDs are derived from content under the `2.25` root.
