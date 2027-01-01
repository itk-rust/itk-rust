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

## Where DICOM reading differs from ITK

| the file | `itk` (this project) | ITK 5.4.8 |
| -------- | -------------------- | --------- |
| one slice, no spacing between slices | third spacing is the slice thickness | 1 |
| only `ImagerPixelSpacing` on a CT object | uses it | 1 |
| `MONOCHROME1` | stored values, so a viewer shows it inverted | negates the values |
| RT dose | scaled to dose units | stored integers |

This was a one-off run, not part of CI. Compressed DICOM, files from scanners,
and Windows and Linux hosts were not covered.
