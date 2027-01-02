# Tasks

Remaining work, as of 0.2.0 (2027-01-02). The goal is every real capability of
ITK, in Rust. It is not reached: of the 1026 classes the ITK 5.4.8 Python
package wraps, 299 are ported, 60 partly, 167 have no meaning in Rust, and
**500 remain**. [spec/coverage.md](spec/coverage.md) lists them per module;
`interop/coverage/*.tsv` holds the reason for each.

## Release and packaging

- [ ] Chocolatey: push 0.2.0. It was refused for 0.1.1 while the first version,
      0.1.0, was still in moderation. 0.1.0 needs approval or rejection.
- [ ] Winget: wait for the review of microsoft/winget-pkgs pull request 524898.
- [ ] APT: create `itk-rust/apt` with GitHub Pages and a GPG signing key
      (a maintainer must own the key), then `bin/apt-repository`.
- [ ] Decide whether to yank 0.1.0, which has known bugs.

## Command line

The `itk` command does not reach most of the new library functions.

- [ ] Expose the new filters, segmentations, and distance maps.
- [ ] `register --metric mattes`, through `ImageRegistrationMethod`.
- [ ] Series input and output for the new formats.

## Tidying the library

- [ ] Three modules read and write ITK transform files
      (`transform_file`, `formats::transforms`,
      `registration_transform_file`): make them one.
- [ ] `register` and `ImageRegistrationMethod` overlap.
- [ ] `otsu` and `histogram_threshold` give masks of opposite polarity;
      `connected_components` and `connected_component` number objects
      differently. Name or document the difference in one place.

## Types

- [ ] Vector, colour, tensor, and complex pixels (now separate scalar images).
- [ ] More than four dimensions.
- [ ] Label maps as a type; meshes, quad-edge meshes, and spatial objects.

## Formats

- [ ] Codecs: TIFF, JPEG, JPEG 2000, HDF5 (images and transforms), MINC, LSM.
- [ ] Compressed, enhanced multi-frame, and colour DICOM.
- [ ] NIfTI-2.
- [ ] Mesh formats (needs a mesh type).
- [ ] GE, Siemens, and Bruker scanner files (needs real sample files; ITK
      cannot write them).
- [ ] Regular-expression and archetype series names, MetaArray.

## Registration and transforms

- [ ] Demons variants and their multi-resolution driver.
- [ ] Displacement field operations: warp, Jacobian determinant, exponential,
      compose, invert, transform to field.
- [ ] Transform initializers: centred, versor, landmark, B-spline.
- [ ] Joint histogram mutual information, LBFGSB, kernel transforms.
- [ ] Test CT to MR registration on realistic phantom data.

## Filtering

- [ ] Level sets, narrow band, and anti-aliasing filters.
- [ ] Paths, Voronoi, super pixels, bias correction.
- [ ] B-spline downsample, upsample, and control-point filters.
- [ ] FFT discrete Gaussian, Hough transforms, vector curvature diffusion.
- [ ] `divide_real`, `divide_floor`, `unary_minus`, and the comparison
      filters (ITK's Python package cannot check them).
- [ ] Vector rescale, custom colour maps, contour overlay.
- [ ] Integer histogram matching and reference-histogram input.
- [ ] Expand and warp with other interpolators; contours of label images.

## Segmentation

- [ ] Hierarchical watershed, isolated watershed, toboggan.
- [ ] Li, Kittler-Illingworth, and triangle thresholds; multiple Otsu;
      kappa-sigma; threshold labeler.
- [ ] Accumulate and projection filters; adaptive histogram equalization;
      image moments; PCA shape model.
- [ ] K-means and Bayesian classifiers; label voting, multi-label STAPLE,
      voting hole filling.
- [ ] Threshold maximum connected components; vector connected components;
      object morphology; function (non-flat) morphology; annulus, polygon, and
      image structuring elements.
- [ ] Fast marching target points and topology constraints; oriented bounding
      box and label merge filters; narrow-band distance maps.

## Verification

- [ ] Compare `i8`, `u32`, `i32`, `f64`, 1D, and 4D more widely with ITK.
- [ ] Compare with files from scanners.
- [ ] Run `interop/run.sh` on Windows.
