# Interoperability with ITK

Checked on 2027-01-01 against the `itk` 5.4.8 Python wheel on macOS (arm64):

- NIfTI, NRRD, and MetaImage written by ITK, including oblique and mirrored
  directions, compressed and not, 2D to 4D, read and rewritten by `itk`, then
  read by ITK: size, spacing, origin, direction, and pixels agree.
- A DICOM series written by `itk fake --dicom` reads in ITK (GDCM) with the same
  geometry and pixels as the NIfTI of the same phantom.
- `.tfm` affine files are exchanged in both directions, and resampling with them
  agrees.
- Median (radius 1) and binary threshold results are identical. Gaussian
  smoothing differs from `DiscreteGaussianImageFilter` by about 1% of the image
  standard deviation, mean absolute, away from the border; the kernels differ.

## Where NIfTI reading differs from ITK

Found by comparing hand-made headers. Files written by ITK are not affected in
the cases above, but files from other software can be.

| the header | `itk` (this project) | ITK 5.4.8 |
| ---------- | -------------------- | --------- |
| `sform` and `qform` both set and different | uses `sform` | uses `qform`, unless the `sform` code is 1 (scanner) |
| neither set | index axes are RAS | index axes are LPS: x and y point the other way |
| `sform` column lengths differ from `pixdim` | spacing from `sform` | spacing from `pixdim` |
| `scl_slope` is 0 and `scl_inter` is not | no scaling, as the standard says | adds `scl_inter` |
| `pixdim` negative, which the standard does not allow | its size is used | the axis is also reversed |
| `sform` with shear | read, with axes that are not perpendicular | refused |
| a fourth or later dimension of size 1 | a fourth dimension is kept | dropped, giving 3D |

A MetaImage `TransformMatrix` whose columns are not unit vectors is read with
their lengths moved into the spacing, so pixels stay put. ITK keeps the matrix
as written.

## Where DICOM reading differs from ITK

| the file | `itk` (this project) | ITK 5.4.8 |
| -------- | -------------------- | --------- |
| one slice, no spacing between slices | third spacing is the slice thickness | 1 |
| only `ImagerPixelSpacing` on a CT object | uses it | 1 |
| `MONOCHROME1` | stored values, so a viewer shows it inverted | negates the values |
| RT dose | scaled to dose units | stored integers |
| orientation more than 0.002 from perpendicular unit vectors | refused | normalised and read |
| series with a gantry tilt | refused | read as if not tilted |

PNG spacing is exchanged with ITK in both directions. A `sBIT` chunk is not
applied, so samples come back as stored; ITK shifts them down.

## Filters and segmentation

Compared on random oblique 2D and 3D images of `u8`, `i16`, `u16`, and
`f32`. Crop, shrink, median, Laplacian, connected components, region growing,
binary morphology with a ball of radius 1 to 3, hole filling, label overlap,
and statistics agree. Mean, window, rescale, and linear resampling agree apart
from the rounding below. These differ on purpose:

| operation | `itk` (this project) | ITK 5.4.8 |
| --------- | -------------------- | --------- |
| flip | reverses pixels, grid unchanged | `FlipImageFilter` moves the grid |
| slice of an oblique volume | origin is the slice's first pixel, along the kept axes | origin is the volume's |
| projection | drops the axis | keeps it, with size 1 |
| gradient at the border | one-sided difference | repeats the edge pixel |
| resample past the old edge | repeats the edge | default value |
| mean, window, rescale, resample of an integer image | rounds to nearest | truncates, so values can be 1 lower in size |
| Otsu | class means from the pixel values; marks the brighter class | means from bin centres; marks the darker class |

The two Otsu thresholds are reported differently and can part a few pixels
differently. In 192 random images, ITK's split never separated the classes
better than ours.

## Since 0.2.0

The comparisons are in [`interop/`](../interop) and run with
`interop/run.sh`, on synthetic data: the command's file, DICOM, transform,
filter, and segmentation results, and one script for each family of ported
library filters. On macOS (arm64) all 40,779 checks pass.

A passing check means agreement within the script's tolerance, or, where
`itk` deliberately differs, agreement on what should still agree. The
differences are in each item's documentation and in the comments of the
scripts. Compressed DICOM and files from scanners are not covered, and `i8`,
`u32`, `i32`, `f64`, 1D, and 4D images only in part.
