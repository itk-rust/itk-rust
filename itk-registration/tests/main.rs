//! Tests of `itk-registration`.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

use itk_core::interpolate::Interpolation;
use itk_core::transform::{Affine, TransformKind};
use itk_core::{Geometry, Image};
use itk_registration::{Metric, Options, register};

/// Smooth blobs with no rotational symmetry.
fn blobs<const N: usize>(size: [usize; N]) -> Image<f32> {
    let geometry = Geometry::new(&size).unwrap();
    let g = geometry.clone();
    let centre = g.center();
    Image::from_fn(geometry, |i| {
        let p = g.index_to_point(&i.map(|v| v as f64));
        let blob = |dx: f64, dy: f64, wx: f64, wy: f64, height: f64| {
            let x = (p[0] - centre[0] - dx) / wx;
            let y = (p[1] - centre[1] - dy) / wy;
            let z = (p[2] - centre[2]) / 10.0;
            height * (-(x * x + y * y + z * z)).exp()
        };
        (blob(0.0, 0.0, 18.0, 11.0, 100.0)
            + blob(12.0, -8.0, 6.0, 6.0, 120.0)
            + blob(-10.0, 9.0, 5.0, 8.0, 60.0)) as f32
    })
    .unwrap()
}

/// The fixed image, made by pulling the moving image through `truth`.
fn displaced(moving: &Image<f32>, truth: &Affine) -> Image<f32> {
    itk_filter::resample(moving, moving.geometry(), truth, Interpolation::Linear, 0.0).unwrap()
}

#[test]
fn recovers_a_translation() {
    let moving = blobs([64, 64]);
    let truth = Affine::centered(&[1.0, 0.0, 0.0, 1.0], &[5.0, -3.0], &[0.0, 0.0]).unwrap();
    let options = Options {
        transform: TransformKind::Translation,
        ..Default::default()
    };
    let result = register(&displaced(&moving, &truth), &moving, &options).unwrap();
    let p = result.transform.parameters();
    assert!(
        (p[0] - 5.0).abs() < 0.1 && (p[1] + 3.0).abs() < 0.1,
        "{p:?}"
    );
}

#[test]
fn recovers_a_rigid_motion_despite_an_intensity_change() {
    let moving = blobs([64, 64]);
    let (s, c) = 0.15f64.sin_cos();
    let centre = moving.geometry().center();
    let truth = Affine::centered(&[c, -s, s, c], &[3.0, 2.0], &centre[..2]).unwrap();
    let fixed = displaced(&moving, &truth).map(|v| 0.5 * v + 40.0);
    let options = Options {
        metric: Metric::Correlation,
        ..Default::default()
    };
    let result = register(&fixed, &moving, &options).unwrap();
    let p = result.transform.parameters();
    assert!((p[0] - 0.15).abs() < 0.01, "{p:?}");
    assert!(
        (p[1] - 3.0).abs() < 0.2 && (p[2] - 2.0).abs() < 0.2,
        "{p:?}"
    );
    assert!(result.metric < -0.999, "{}", result.metric);
}

#[test]
fn recovers_a_translation_in_3d() {
    let moving = blobs([48, 48, 32]);
    let identity = Affine::identity(3);
    let mut truth = identity;
    truth.offset = [3.0, -2.0, 2.0, 0.0];
    let result = register(&displaced(&moving, &truth), &moving, &Options::default()).unwrap();
    let p = result.transform.parameters();
    assert!(
        (p[3] - 3.0).abs() < 0.2 && (p[4] + 2.0).abs() < 0.2 && (p[5] - 2.0).abs() < 0.2,
        "{p:?}"
    );
}

#[test]
fn values_that_are_not_numbers_are_an_error_not_an_identity() {
    let good = blobs([32, 32]);
    for value in [f32::NAN, f32::INFINITY] {
        let mut bad = good.clone();
        bad.data_mut()[32 * 16 + 16] = value;
        for metric in [Metric::MeanSquares, Metric::Correlation] {
            let options = Options {
                metric,
                ..Options::default()
            };
            for (fixed, moving) in [(&bad, &good), (&good, &bad)] {
                let error = register(fixed, moving, &options).unwrap_err();
                assert!(error.to_string().contains("finite"), "{metric:?}: {error}");
            }
        }
    }
}

#[test]
fn unusable_inputs_are_errors() {
    let image = blobs([32, 32]);
    assert!(register(&image, &blobs([16, 16, 16]), &Options::default()).is_err());
    let far = Geometry::new(&[32, 32])
        .unwrap()
        .with_origin(&[1e6, 0.0])
        .unwrap();
    let away = Image::new(far, image.data().to_vec()).unwrap();
    assert!(register(&image, &away, &Options::default()).is_err());
    let options = Options {
        levels: vec![],
        ..Default::default()
    };
    assert!(register(&image, &image, &options).is_err());
}
