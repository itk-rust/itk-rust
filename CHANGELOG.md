# Changelog

## Unreleased

Fixes:

- `itk resample` with a mistyped spacing now fails with a message instead of
  trying to allocate the result. Resampling and padding are limited to 2^31
  pixels.
- Writing a file no longer writes through a file or link already present at the
  temporary name.
- `itk register` on images holding NaN or infinite values reported success and
  returned the starting transform. It now fails with a message.
- `itk filter rescale` no longer turns the whole image into zeros or NaN when
  one pixel is infinite, and refuses a `--min` or `--max` that is not finite.
- An enormous morphology radius crashed instead of reporting an error.
- `itk fake` with an enormous `--size` crashed or ran without end. Phantoms
  are limited to 2^31 pixels, and a negative or non-finite `--noise` is refused
  rather than ignored.

And to DICOM input:

- A few damaged bytes could make the reader allocate gigabytes. Declared
  lengths are now checked against the file before it is parsed.
- A structured report or other object without an image no longer stops a series
  from being read.
- A series that cannot be decoded, such as a colour scout, no longer stops
  another series in the same directory from being chosen.

And to DICOM geometry and values:

- An RT dose grid got a frame spacing of 1 mm whatever its frame offsets said,
  and its values were left unscaled.
- A multi-frame volume with a negative spacing between slices was read with its
  slices stacked the wrong way.
- A nuclear medicine volume was placed at the origin, ignoring the position and
  orientation of its detector.
- A modality lookup table was ignored. Such a file is now refused, as is one
  whose high bit does not match its bits stored.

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
