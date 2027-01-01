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

This was a one-off run, not part of CI. Compressed DICOM, files from scanners,
and Windows and Linux hosts were not covered.
