//! Tests of `itk-core`.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

use itk_core::interpolate::{Interpolation, sample};
use itk_core::transform::{Transform, TransformKind};
use itk_core::{AnyImage, Geometry, Image, Pixel};

#[test]
fn points_and_indices_round_trip_on_an_oblique_grid() {
    let (s, c) = 0.5f64.sin_cos();
    let g = Geometry::new(&[5, 6, 7])
        .unwrap()
        .with_spacing(&[0.5, 2.0, 3.0])
        .unwrap()
        .with_origin(&[10.0, -4.0, 2.0])
        .unwrap()
        .with_direction(&[c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0])
        .unwrap();
    let point = g.index_to_point(&[1.0, 2.0, 3.0]);
    let index = g.point_to_index(&point);
    for (a, b) in index.iter().zip([1.0, 2.0, 3.0, 0.0]) {
        assert!((a - b).abs() < 1e-12);
    }
}

#[test]
fn bad_geometry_is_rejected() {
    assert!(Geometry::new(&[]).is_err());
    assert!(Geometry::new(&[4, 0]).is_err());
    assert!(Geometry::new(&[1, 1, 1, 1, 1]).is_err());
    assert!(Geometry::new(&[usize::MAX, 2]).is_err());
    let g = Geometry::new(&[2, 2]).unwrap();
    assert!(g.clone().with_spacing(&[1.0, 0.0]).is_err());
    assert!(g.clone().with_spacing(&[1.0, f64::NAN]).is_err());
    assert!(g.clone().with_direction(&[1.0, 1.0, 1.0, 1.0]).is_err());
    assert!(Image::new(g, vec![0u8; 3]).is_err());
}

#[test]
fn integer_conversion_rounds_and_saturates() {
    assert_eq!(u8::from_f64(-3.0), 0);
    assert_eq!(u8::from_f64(300.0), 255);
    assert_eq!(i16::from_f64(-1.6), -2);
    assert_eq!(i16::from_f64(f64::NAN), 0);
    let image = Image::new(Geometry::new(&[2]).unwrap(), vec![-1.0f32, 70000.0]).unwrap();
    assert_eq!(AnyImage::from(image).cast::<u16>().data(), [0, u16::MAX]);
}

#[test]
fn images_on_different_grids_do_not_combine() {
    let a = Image::filled(Geometry::new(&[2, 2]).unwrap(), 1u8).unwrap();
    let shifted = Geometry::new(&[2, 2])
        .unwrap()
        .with_origin(&[1.0, 0.0])
        .unwrap();
    let b = Image::filled(shifted, 1u8).unwrap();
    assert!(a.zip_map(&b, |x, y| x + y).is_err());
}

#[test]
fn interpolation() {
    let image = Image::new(
        Geometry::new(&[2, 2]).unwrap(),
        vec![0.0f32, 10.0, 20.0, 30.0],
    )
    .unwrap();
    let linear = |x, y| sample(&image, &[x, y, 0.0, 0.0], Interpolation::Linear);
    assert_eq!(linear(0.5, 0.5), Some(15.0));
    assert_eq!(
        linear(-0.4, 0.0),
        Some(0.0),
        "half a pixel past the edge is inside"
    );
    assert_eq!(linear(-0.6, 0.0), None);
    assert_eq!(linear(1.5, 0.0), None);
    assert_eq!(linear(f64::NAN, 0.0), None);
    let nearest = sample(&image, &[0.6, 0.4, 0.0, 0.0], Interpolation::Nearest);
    assert_eq!(nearest, Some(10.0));
}

#[test]
fn rigid_transforms_are_rotations_about_the_centre() {
    let center = [1.0, 2.0, 3.0, 0.0];
    let mut t = Transform::new(TransformKind::Rigid, 3, center).unwrap();
    t.set_parameters(&[0.3, -0.2, 0.5, 0.0, 0.0, 0.0]).unwrap();
    let map = t.to_affine().unwrap();
    for (a, b) in map.apply(&center).iter().zip(center) {
        assert!((a - b).abs() < 1e-12);
    }
    for r in 0..3 {
        for c in 0..3 {
            let dot: f64 = (0..3).map(|k| map.matrix[r][k] * map.matrix[c][k]).sum();
            assert!((dot - f64::from(u8::from(r == c))).abs() < 1e-12);
        }
    }
    assert!(Transform::new(TransformKind::Rigid, 4, center).is_err());
}
