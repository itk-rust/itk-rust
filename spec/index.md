# Specification

## Model

- An image has 1 to 4 axes of scalar pixels: `u8 i8 u16 i16 u32 i32 f32 f64`.
- Index 0 varies fastest in memory.
- `point = origin + direction * (spacing * index)`, millimetres, LPS.
  `origin` is the centre of pixel zero. `direction` is row-major; column *c* is
  the direction of axis *c*, and it must be finite and invertible. Spacing is
  positive, finite, and not subnormal. Readers give unit columns, moving any other length into the spacing.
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
- Writes go to a temporary neighbour, newly created, and are renamed into
  place. An existing file or link is never written through.

## Formats

- NIfTI-1 single file. `sform` is used if its code is positive, else `qform`,
  else spacing alone, with the index axes taken as RAS. RAS is converted to
  LPS. Metres and micrometres become millimetres; milliseconds and microseconds
  become seconds. `scl_slope`/`scl_inter` are applied when the slope is not
  zero. A 1D or 2D file tilted out of its axes is read as a one-slice 3D image.
  Writing refuses geometry that single precision cannot hold. Where
  these differ from ITK, see [interoperability](interoperability.md).
- A PNG `sCAL` chunk that gives no positive spacing is ignored, as ITK does.
- NRRD: raw, gzip, and ASCII encodings; LPS, RAS, and LAS spaces. Without
  `space directions`, `spacings` and `axis mins` place the image, and a space
  origin, spacings in a space, or mins and maxs without spacings are refused.
  An axis of a kind other than space or time is refused, as are an unknown or
  repeated field, a line that is not a field, comment, or key/value pair, and
  spacings or mins and maxs beside `space directions`. The words of `type`,
  `encoding`, `endian`, and `centers` are read in either case.
- MetaImage: `.mha` and `.mhd`; `TransformMatrix` lists axis directions one
  after another. As in MetaIO, `=` or `:` ends a key, and a boolean is true when
  it begins with `T`, `t`, or `1`. ITK writes a metadata value of several lines
  as it is, so a line with neither separator is ignored, unless it is the name
  of a field that is read followed by nothing but numbers or booleans, which is
  an error.
- ITK transform text: one affine, translation, identity, `Euler2D`,
  `Euler3D`, or `VersorRigid3D` transform is read; affine is written.
- PNG: 2D grayscale, 8 or 16 bit. Spacing is read from and written to the
  `sCAL` chunk, whose numbers are taken as millimetres, as ITK does. Origin and
  direction are not stored. A file too small to hold the pixels its header
  declares is refused before they are allocated.

## DICOM

- Native (uncompressed) transfer syntaxes, monochrome, classic single or
  multi-frame. Enhanced multi-frame is refused.
- `ImageOrientationPatient` must be two perpendicular unit vectors, to 0.002,
  and is then made exactly so. A series is written only from perpendicular unit
  axes.
- Before a file is parsed its structure is checked: every declared length fits
  in the file and in its enclosing item, numeric values hold whole numbers, an element that is US or SS by
  the pixels is never a sequence,
  items and delimiters are where the standard puts them, and sequences nest at
  most 64 deep.
- In a series, objects of a class that has no image (reports, presentation
  states, plans, and the like) are ignored. A slice that cannot be decoded is an
  error when its series is the one being read.
- Rescale slope and intercept are applied, as is the dose grid scaling of an RT
  dose; integral results use the smallest of `i16`, `u16`, `i32` that fits,
  otherwise `f32`. A modality lookup table, or a high bit other than one less
  than the bits stored, is refused.
- In a multi-frame file the frame step is taken from the dose frame offsets,
  else the spacing between slices, else the slice thickness. A negative step
  runs against the slice normal. Uneven offsets are refused. A nuclear medicine
  volume takes position and orientation from its one detector.
- A series is ordered along the slice normal. Missing, duplicated, unevenly
  spaced, or gantry-tilted slices are errors, as is an ambiguous series choice.
  A stack counts as tilted when its far end lies more than 0.01 mm plus 0.002
  of its length to one side of the normal.
- Written files are Secondary Capture, for test data only.

## Command line

- With no arguments, print the same text as `--help` and exit 0. `itk fake`,
  `itk filter`, and `itk segment` with nothing after them do the same for their
  own `--help`.
- A command that fails exits non-zero and says why on standard error.
- `info` and `convert` take `--series` to choose a series in a DICOM directory.

## Processing

- Resampling and padding refuse to produce more than 2^31 pixels.
- Rescaling takes its range from the finite values. The command line refuses a
  new range that is not finite.
- Morphology refuses a radius above 64.
- Registration fails if the similarity is not a finite number, rather than
  return the transform it started with.
- The median and binary morphology use all available processors. Their results
  do not depend on how many.
- Neighbourhoods repeat the edge pixel past the border. The gradient is the
  exception: its differences are one-sided at the border.
- Binary closing adds a background margin of the radius first, so objects near
  the edge do not spread to it.
- `sigma` for Gaussian smoothing is in millimetres.
- A resampling transform maps output points to input points.
- Interpolators treat points within half a pixel of the edge as inside.
- Binary erosion treats outside the image as foreground; dilation as
  background.
- Otsu marks the class **above** the threshold (ITK marks the other by default).
  Class means come from the pixel values, not from bin centres. Of equally good
  splits, the lowest is taken.
- Shrinking an integer image rounds a half upwards, as ITK does.
- Connected components are labelled from largest to smallest.
- Rigid 3D rotation composes as `Rz * Rx * Ry`, about the fixed image centre.

## Synthetic data

- Equal arguments and seed give equal output.
- A phantom of more than 2^31 pixels, or noise that is negative or not finite,
  is refused.
- DICOM UIDs are derived from content under the `2.25` root.
