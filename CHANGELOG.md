# Changelog

## 0.2.0 (2027-01-02)

Many more of ITK's capabilities, in the libraries. Each was compared with ITK
5.4.8; [spec/coverage.md](spec/coverage.md) says what is ported and what is not,
and each item's documentation says where it differs from ITK. The `itk` command
gains the new file formats, but not yet commands for the new filters.

- `itk-filter`: pixel math, comparison, noise, and colour maps; recursive and
  discrete Gaussians and derivatives, edge and Hessian filters, anisotropic
  diffusion, curvature flow; padding, tiling, pasting, warping, contours, label
  overlays, and synthetic sources.
- `itk-segmentation`: nine automatic threshold methods; grayscale and binary
  morphology, reconstruction, region growing, watershed; distance maps, label
  shape and intensity statistics, fast marching, FFT, convolution, and
  deconvolution.
- `itk-registration`: `ImageRegistrationMethod` with Mattes mutual
  information, masks, several optimizers, and resolution levels.
- `itk-core`: 19 matrix transforms, B-spline, displacement field, and composite
  transforms, and more interpolators.
- `itk-io`: legacy VTK, MRC, GIPL, BMP, Bio-Rad, Stimulate, NIfTI `.hdr`/`.img`
  pairs, `.nhdr` output, image series, and MATLAB transform files.

Breaking: `itk_io::Format` has new variants.

## 0.1.1 (2027-01-02)

Please upgrade. 0.1.0 can read some images with the wrong geometry or pixel
values, and a damaged DICOM file can make it allocate gigabytes.

- The median filter and binary morphology use all processors, and are several
  times faster on large volumes.

- `.tfm` files holding an identity, `Euler2D`, `Euler3D`, or `VersorRigid3D`
  transform, as ITK registrations often write, are now read.

- `itk fake`, `itk filter`, and `itk segment` with nothing after them print
  the same help as with `--help`, and succeed.

- `itk info` and `itk convert` take `--series`, to choose one series of a DICOM
  directory that holds several.

- An error reading or writing a file now names the file, and a missing
  directory is no longer reported as an unknown format.

- PNG pixel spacing is read and written, in the `sCAL` chunk that ITK uses.
  Before, a PNG written by ITK lost its spacing.

Fixes:

- `itk resample` with a mistyped spacing now fails with a message instead of
  trying to allocate the result. Resampling and padding are limited to 2^31
  pixels.
- Writing a file no longer writes through a file or link already present at the
  temporary name.
- `itk register` on images holding NaN or infinite values reported success and
  returned the starting transform. It now fails with a message.
- `itk segment otsu` could choose a slightly wrong threshold, because it
  estimated each class mean from the centres of the histogram bins.
- `itk filter shrink` rounded a negative half away from zero; it now rounds it
  upwards, as ITK does.
- `itk filter rescale` no longer turns the whole image into zeros or NaN when
  one pixel is infinite, and refuses a `--min` or `--max` that is not finite.
- An enormous morphology radius crashed instead of reporting an error.
- Binary closing spread objects near the image edge out to the edge.
- `itk fake` with an enormous `--size` crashed or ran without end. Phantoms
  are limited to 2^31 pixels, and a negative or non-finite `--noise` is refused
  rather than ignored.

And to DICOM input:

- A few damaged bytes could make the reader allocate gigabytes. Declared
  lengths are now checked against the file before it is parsed.
- A structured report or other object without an image no longer stops a series
  from being read.
- A series that cannot be decoded, such as a colour or compressed scout, no
  longer stops another series in the same directory from being chosen.
- A slice thickness or slice spacing that is present but empty, as the standard
  allows, no longer makes the file unreadable.

And to DICOM geometry and values:

- An RT dose grid got a frame spacing of 1 mm whatever its frame offsets said,
  and its values were left unscaled.
- A multi-frame volume with a negative spacing between slices was read with its
  slices stacked the wrong way.
- A nuclear medicine volume was placed at the origin, ignoring the position and
  orientation of its detector.
- A series with a gantry tilt of up to about 2.5 degrees was read as if it had
  none, misplacing the far slices. It is now refused.
- A modality lookup table was ignored. Such a file is now refused, as is one
  whose high bit does not match its bits stored.

And to headers:

- A MetaImage header using `:` for `=` lost its spacing and origin, and one
  writing a boolean as `T` or `1` had its pixels misread. Both are now read as
  ITK reads them, and a field written without a separator is refused.
- A NRRD `endian: BIG` was read as little-endian, and `NODE` centers as cells.
  These words, `type`, and `encoding` are now read in either case.
- A NRRD header with an unknown, repeated, or malformed field, or with spacings
  beside space directions, was read as if the line were not there. It is now
  refused.

And to geometry that no image should have:

- A MetaImage `TransformMatrix` or an API call could give a direction holding
  infinity or NaN. It is now refused. Other axis lengths in a MetaImage matrix
  are moved into the spacing, so directions are unit vectors.
- A DICOM orientation that is not two perpendicular unit vectors is refused,
  and the rounding in one that is gets removed. Writing a DICOM series from
  sheared or scaled axes, which could not be read back, is refused.
- A 1D NIfTI image turned out of its axis was read with a direction shorter
  than one. It is now read as a 3D slab, as 2D images are.
- Writing NIfTI silently stored infinity or zero for geometry too large or small
  for single precision. It now fails with a message.
- Spacing too small to hold at full precision is refused.
- A few bytes of PNG, or a small colour PNG, could make the reader allocate
  hundreds of megabytes.

And to NRRD and NIfTI input:

- NRRD `axis mins` were ignored, so such an image was placed at the origin.
- A NRRD space origin without space directions was silently dropped. It is now
  an error, as are spacings in a space without directions.
- A NRRD vector or colour image could be read as a scalar image with one more
  axis. It is now refused.
- A NIfTI time step in milliseconds or microseconds was kept as if it were in
  seconds, and written out as seconds.

## 0.1.0 (2027-01-01)

First version: `itk-core`, `itk-io`, `itk-dicom`, `itk-filter`,
`itk-segmentation`, `itk-registration`, `itk-fake`, `itk-cli`, and the
`itk` umbrella crate, packaging for Cargo, Homebrew, APT, Chocolatey, Winget,
and Scoop, and the website. Run with no arguments, `itk` prints its help.
