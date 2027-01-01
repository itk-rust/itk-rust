//! Each feature re-exports its crate.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

#[test]
fn the_umbrella_reaches_every_crate() {
    let phantom = itk::fake::head_ct([24, 24, 12], 0.0, 1).unwrap();
    let smooth = itk::filter::gaussian(&phantom.image, 1.0).unwrap();
    let (mask, _) = itk::segmentation::otsu(&smooth, 128).unwrap();
    assert_eq!(mask.geometry(), phantom.image.geometry());
    let _: itk::registration::Options = Default::default();
    let _: itk::dicom::SeriesInfo = Default::default();
    assert!(itk::io::Format::of(std::path::Path::new("a.nii")).is_ok());
    let _: fn() -> std::process::ExitCode = itk::cli::run;
}
