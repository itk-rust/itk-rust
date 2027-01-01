//! Tests of `itk-dicom`.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

use std::path::PathBuf;

use itk_core::{AnyImage, Geometry, Image};
use itk_dicom::{SeriesInfo, read_file, read_series, write_series};

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("itk-dicom-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn volume(z_size: usize) -> Image<i16> {
    let (s, c) = 0.3f64.sin_cos();
    let geometry = Geometry::new(&[6, 5, z_size])
        .unwrap()
        .with_spacing(&[0.5, 0.75, 2.5])
        .unwrap()
        .with_origin(&[-100.0, 20.0, 5.0])
        .unwrap()
        .with_direction(&[c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0])
        .unwrap();
    Image::from_fn(geometry, |i| (i[0] + 10 * i[1] + 100 * i[2]) as i16 - 200).unwrap()
}

#[test]
fn a_series_round_trips_with_its_geometry() {
    let scratch = Scratch::new("series");
    let image = volume(4);
    write_series(&scratch.0, &image, &SeriesInfo::default()).unwrap();
    // Files that are not DICOM are ignored.
    std::fs::write(scratch.0.join("notes.txt"), "hello").unwrap();
    let AnyImage::I16(back) = read_series(&scratch.0, None).unwrap() else {
        panic!("expected i16");
    };
    assert_eq!(back.data(), image.data());
    let (a, b) = (image.geometry(), back.geometry());
    assert_eq!(a.size(), b.size());
    for (x, y) in a
        .spacing()
        .iter()
        .chain(a.origin())
        .zip(b.spacing().iter().chain(b.origin()))
    {
        assert!((x - y).abs() < 1e-4, "{x} {y}");
    }
    for (x, y) in a.direction().iter().zip(b.direction()) {
        assert!((x - y).abs() < 1e-4, "{x} {y}");
    }
}

#[test]
fn one_file_is_one_slice() {
    let scratch = Scratch::new("single");
    write_series(&scratch.0, &volume(2), &SeriesInfo::default()).unwrap();
    let one = read_file(scratch.0.join("slice00002.dcm")).unwrap();
    assert_eq!(one.geometry().size(), [6, 5, 1]);
    assert!((one.geometry().origin()[2] - 7.5).abs() < 1e-4);
}

#[test]
fn a_missing_slice_is_an_error_not_a_wrong_volume() {
    let scratch = Scratch::new("gap");
    write_series(&scratch.0, &volume(4), &SeriesInfo::default()).unwrap();
    std::fs::remove_file(scratch.0.join("slice00002.dcm")).unwrap();
    let error = read_series(&scratch.0, None).unwrap_err().to_string();
    assert!(error.contains("uneven slice spacing"), "{error}");
}

#[test]
fn two_series_need_a_choice() {
    let scratch = Scratch::new("two");
    let (a, b) = (scratch.0.join("a"), scratch.0.join("b"));
    write_series(&a, &volume(2), &SeriesInfo::default()).unwrap();
    write_series(&b, &volume(3), &SeriesInfo::default()).unwrap();
    for (k, file) in std::fs::read_dir(&b).unwrap().enumerate() {
        std::fs::copy(file.unwrap().path(), a.join(format!("other{k}.dcm"))).unwrap();
    }
    let error = read_series(&a, None).unwrap_err().to_string();
    assert!(error.contains("2 series"), "{error}");
    let uid = error.rsplit(", ").next().unwrap();
    assert!(read_series(&a, Some(uid)).is_ok());
}

#[test]
fn empty_and_broken_inputs_are_errors() {
    let scratch = Scratch::new("broken");
    assert!(read_series(&scratch.0, None).is_err());
    let path = scratch.0.join("bad.dcm");
    let mut bytes = vec![0u8; 128];
    bytes.extend_from_slice(b"DICMgarbage");
    std::fs::write(&path, bytes).unwrap();
    assert!(read_file(&path).is_err());
    assert!(read_series(&scratch.0, None).is_err());
}
