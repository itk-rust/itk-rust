# ITK for Rust

Read, write, and process medical images in pure Rust: a set of crates and the
`itk` command, inspired by the [Insight Toolkit (ITK)](https://itk.org).

> **Status: 0.2.0.** The crates are on crates.io, so `cargo install itk` works.
> The other package channels below are not all available yet; see
> [INSTALL.md](INSTALL.md).

> This is an independent project. It is not ITK, not a binding to ITK, and not
> affiliated with or endorsed by NumFOCUS or the Insight Software Consortium.
> It covers a small part of what ITK does. It is **not a medical device**.

## Crates

| crate | what it does |
| ----- | ------------ |
| [`itk`](itk) | The crate to add: all the libraries by feature, and the `itk` command |
| [`itk-core`](itk-core) | Images with physical geometry, pixel types, interpolation, transforms |
| [`itk-io`](itk-io) | NIfTI, NRRD, MetaImage, PNG, VTK, MRC, GIPL, BMP, Bio-Rad, Stimulate, transform files |
| [`itk-dicom`](itk-dicom) | DICOM reading; synthetic DICOM series writing |
| [`itk-filter`](itk-filter) | Pixel math, smoothing, derivatives, diffusion, grids, resampling, statistics |
| [`itk-segmentation`](itk-segmentation) | Thresholds, morphology, region growing, watershed, distances, labels, FFT |
| [`itk-registration`](itk-registration) | Registration, including Mattes mutual information |
| [`itk-fake`](itk-fake) | Synthetic phantoms with ground truth |
| [`itk-cli`](itk-cli) | The command line |

## Try it

```sh
git clone https://github.com/itk-rust/itk-rust.git && cd itk-rust
cargo install --path itk --locked

itk fake head-ct head.nii.gz --labels truth.nrrd   # synthetic data
itk info head.nii.gz --stats
itk filter gaussian head.nii.gz smooth.nrrd --sigma 1
itk filter threshold smooth.nrrd bone.mha --lower 500
itk filter slice head.nii.gz slice.nrrd --index 32
itk filter window slice.nrrd slice.png --center 40 --width 80
```

## Install

```sh
cargo install itk                      # any platform with Rust 1.99 or later
brew install itk-rust/tap/itk          # macOS and Linux
sudo apt install itk                   # Debian and Ubuntu: not yet available
```

```powershell
choco install itk                      # Windows
scoop bucket add itk-rust https://github.com/itk-rust/scoop-bucket   # not yet available
scoop install itk-rust/itk             # Windows
```

See [INSTALL.md](INSTALL.md).

## How it was checked

Besides the tests (`cargo test`), files and filter results are compared with
the reference ITK 5.4.8 by the scripts in [interop/](interop). See
[spec/interoperability.md](spec/interoperability.md).

## How much of ITK is here

Part of it. Of the 1026 classes in ITK's Python package, 299 are ported, 60
partly, and 500 are still to do; the rest have no meaning in Rust. See
[spec/coverage.md](spec/coverage.md) and [tasks.md](tasks.md).

## Documents

- [INSTALL.md](INSTALL.md): command line, libraries, feature flags
- [spec/index.md](spec/index.md): required behaviour
- [COMPARISONS.md](COMPARISONS.md): when to use ITK instead
- [PHI.md](PHI.md): patient data
- [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CHANGELOG.md](CHANGELOG.md)
- [packaging/README.md](packaging/README.md): how releases are made

Website: <https://itk-rust.github.io/> (source in [itk-rust.github.io/](itk-rust.github.io)).

## Credit to ITK

ITK was created in 1999 under the U.S. National Library of Medicine's Visible
Human Project, and has been built by Kitware, universities, and many
contributors since. It is the reference for this work and the right choice for
most serious image analysis. If your research relies on its ideas, cite it:

> McCormick M, Liu X, Jomier J, Marion C, Ibanez L. ITK: enabling reproducible
> research and open science. *Front Neuroinform.* 2014;8:13.
> doi:10.3389/fninf.2014.00013

More in [NOTICE](NOTICE).

## License

[Apache-2.0](LICENSE), the same license as ITK.
