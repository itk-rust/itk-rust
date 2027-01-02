//! Medical image reading, writing, processing, segmentation, and registration
//! in pure Rust.
//!
//! This is an independent project inspired by the
//! [Insight Toolkit (ITK)](https://itk.org), whose concepts, names, and
//! conventions it follows. It is not a binding to ITK, not a complete port of
//! it, and not affiliated with or endorsed by NumFOCUS or the Insight Software
//! Consortium. It is not a medical device.
//!
//! This crate holds no logic: it re-exports the feature crates.
//!
//! | Feature | Module | Crate |
//! | ------- | ------ | ----- |
//! | always | crate root, [`interpolate`], [`transform`] | `itk-core` |
//! | `io` | `itk::io` | `itk-io` |
//! | `dicom` | `itk::dicom` | `itk-dicom` |
//! | `filter` | `itk::filter` | `itk-filter` |
//! | `segmentation` | `itk::segmentation` | `itk-segmentation` |
//! | `registration` | `itk::registration` | `itk-registration` |
//! | `fake` | `itk::fake` | `itk-fake` |
//! | `cli` (default) | `itk::cli` | `itk-cli`, and all of the above |
//!
//! `cli` is on by default so that `cargo install itk` installs the `itk`
//! command. As a library, turn it off and choose:
//!
//! ```toml
//! itk = { version = "0.2", default-features = false, features = ["io", "filter"] }
//! ```

#![forbid(unsafe_code)]

// Compiles the examples in the README with the tests.
#[cfg(all(doctest, feature = "io", feature = "filter"))]
#[doc = include_str!("../README.md")]
struct ReadmeExamples;

pub use itk_core::*;

#[cfg(feature = "cli")]
pub use itk_cli as cli;
#[cfg(feature = "dicom")]
pub use itk_dicom as dicom;
#[cfg(feature = "fake")]
pub use itk_fake as fake;
#[cfg(feature = "filter")]
pub use itk_filter as filter;
#[cfg(feature = "io")]
pub use itk_io as io;
#[cfg(feature = "registration")]
pub use itk_registration as registration;
#[cfg(feature = "segmentation")]
pub use itk_segmentation as segmentation;
