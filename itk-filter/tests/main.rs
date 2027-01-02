//! Tests of `itk-filter`.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

use itk_core::interpolate::Interpolation;
use itk_core::transform::Affine;
use itk_core::{Geometry, Image};
use itk_filter::*;

fn ramp(size: &[usize]) -> Image<i16> {
    let geometry = Geometry::new(size).unwrap();
    let g = geometry.clone();
    Image::from_fn(geometry, |i| g.offset(&i[..g.ndim()]).unwrap() as i16).unwrap()
}

#[test]
fn rescaling_is_not_ruined_by_values_that_are_not_numbers() {
    let geometry = Geometry::new(&[6]).unwrap();
    let values = vec![0.0f32, 1.0, 2.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let image = Image::new(geometry, values).unwrap();
    assert_eq!(
        rescale_intensity(&image, 0u8, 200u8).data(),
        [0, 100, 200, 200, 0, 0]
    );
}

#[test]
fn intensity_filters() {
    let image = ramp(&[5]);
    assert_eq!(
        rescale_intensity(&image, 0u8, 200u8).data(),
        [0, 50, 100, 150, 200]
    );
    let window = intensity_window(&image, 2.0, 2.0, 0u8, 255u8).unwrap();
    assert_eq!(window.data(), [0, 0, 128, 255, 255]);
    assert!(intensity_window(&image, 0.0, 0.0, 0u8, 1u8).is_err());
    assert_eq!(
        binary_threshold(&image, 1.0, 3.0).unwrap().data(),
        [0, 1, 1, 1, 0]
    );
    assert!(binary_threshold(&image, 3.0, 1.0).is_err());
    assert!(binary_threshold(&image, f64::NAN, 1.0).is_err());
    assert_eq!(clamp(&image, 1, 3).data(), [1, 1, 2, 3, 3]);
    assert_eq!(subtract(&image, &image).unwrap().data(), [0; 5]);
    assert_eq!(shift_scale(&image, 1.0, 100_000.0).data(), [i16::MAX; 5]);
    let n = normalize(&image);
    assert!(statistics(&n).mean.abs() < 1e-6);
    assert!((statistics(&n).variance - 1.0).abs() < 1e-6);
}

#[test]
fn statistics_match_hand_values() {
    let s = statistics(&ramp(&[5]));
    assert_eq!(
        (s.count, s.min, s.max, s.mean, s.variance, s.sum),
        (5, 0.0, 4.0, 2.0, 2.5, 10.0)
    );
    let labels = Image::new(Geometry::new(&[5]).unwrap(), vec![0u8, 0, 1, 1, 1]).unwrap();
    let per = label_statistics(&ramp(&[5]), &labels).unwrap();
    assert_eq!(per[&1].mean, 3.0);
    assert_eq!(histogram(&ramp(&[5]), 2, 0.0, 4.0).unwrap(), [2, 3]);
}

#[test]
fn smoothing_preserves_constants_and_removes_impulses() {
    let flat = Image::filled(Geometry::new(&[9, 9, 9]).unwrap(), 7i16).unwrap();
    for v in gaussian(&flat, 2.0).unwrap().data() {
        assert!((v - 7.0).abs() < 1e-5);
    }
    assert_eq!(mean(&flat, 2).unwrap().data(), flat.data());
    let mut spike = flat.clone();
    spike.set(&[4, 4, 4], 1000).unwrap();
    assert_eq!(median(&spike, 1).unwrap().data(), flat.data());
    assert!(gaussian(&flat, -1.0).is_err());
}

#[test]
fn gaussian_sigma_is_in_millimetres() {
    let geometry = Geometry::new(&[101]).unwrap().with_spacing(&[0.5]).unwrap();
    let mut impulse = Image::filled(geometry, 0.0f32).unwrap();
    impulse.set(&[50], 1.0).unwrap();
    let out = gaussian(&impulse, 3.0).unwrap();
    let variance: f64 = out
        .data()
        .iter()
        .enumerate()
        .map(|(i, &v)| f64::from(v) * ((i as f64 - 50.0) * 0.5).powi(2))
        .sum();
    assert!((variance.sqrt() - 3.0).abs() < 0.02, "{}", variance.sqrt());
}

#[test]
fn derivatives_use_physical_units() {
    let geometry = Geometry::new(&[7, 5])
        .unwrap()
        .with_spacing(&[2.0, 1.0])
        .unwrap();
    let image = Image::from_fn(geometry, |i| (6 * i[0]) as f32).unwrap();
    assert!(
        gradient_magnitude(&image, 0.0)
            .unwrap()
            .data()
            .iter()
            .all(|&v| v == 3.0)
    );
    let square = Image::from_fn(image.geometry().clone(), |i| (i[0] * i[0]) as f32).unwrap();
    assert_eq!(laplacian(&square).unwrap().get(&[3, 2]), Some(0.5));
}

/// An image larger than one share of the work, checked pixel by pixel against
/// the definition.
#[test]
fn a_median_shared_between_processors_is_the_same_median() {
    let geometry = Geometry::new(&[67, 53, 11]).unwrap();
    let image = Image::from_fn(geometry, |i| {
        ((i[0] * 7919 + i[1] * 104_729 + i[2] * 1_299_709) % 251) as u8
    })
    .unwrap();
    let filtered = median(&image, 1).unwrap();
    let size = image.geometry().size4();
    for (offset, &value) in filtered.data().iter().enumerate() {
        let index = image.geometry().index_of(offset);
        let mut window = Vec::new();
        for k in 0..27usize {
            let step = [k % 3, k / 3 % 3, k / 9];
            let at: Vec<usize> = (0..3)
                .map(|a| (index[a] + step[a]).saturating_sub(1).min(size[a] - 1))
                .collect();
            window.push(image.get(&at).unwrap());
        }
        window.sort_unstable();
        assert_eq!(value, window[13], "{index:?}");
    }
}

#[test]
fn infinities_go_to_the_ends_even_around_one_value() {
    let geometry = Geometry::new(&[4, 1]).unwrap();
    let values = [5.0f32, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let image = Image::new(geometry, values.to_vec()).unwrap();
    let out = rescale_intensity(&image, 10.0f32, 20.0f32);
    assert_eq!(out.data()[..3], [10.0, 20.0, 10.0]);
    assert!(out.data()[3].is_nan());
}

/// As ITK's `BinShrinkImageFilter`: a half goes up, below zero too.
#[test]
fn shrinking_rounds_halves_upwards() {
    let geometry = Geometry::new(&[6, 1]).unwrap();
    let image = Image::new(geometry, vec![-3i16, -2, -2, -3, 2, 3]).unwrap();
    let small = bin_shrink(&image, &[2, 1]).unwrap();
    assert_eq!(small.data(), [-2, -2, 3]);
    let halves = bin_shrink(&image.cast::<f32>(), &[2, 1]).unwrap();
    assert_eq!(halves.data(), [-2.5, -2.5, 2.5]);
}

#[test]
fn geometry_filters_keep_physical_positions() {
    let image = ramp(&[6, 5, 4]);
    let roi = region_of_interest(&image, &[2, 1, 1], &[3, 2, 2]).unwrap();
    assert_eq!(roi.get(&[0, 0, 0]), image.get(&[2, 1, 1]));
    assert_eq!(roi.geometry().origin(), [2.0, 1.0, 1.0]);
    assert!(region_of_interest(&image, &[4, 0, 0], &[3, 1, 1]).is_err());
    assert!(region_of_interest(&image, &[usize::MAX, 0, 0], &[3, 1, 1]).is_err());

    let padded = pad(&image, &[1, 1, 0], &[0, 0, 1], -1).unwrap();
    assert_eq!(padded.geometry().size(), [7, 6, 5]);
    assert_eq!(padded.geometry().origin(), [-1.0, -1.0, 0.0]);
    assert_eq!(padded.get(&[0, 0, 0]), Some(-1));
    assert_eq!(padded.get(&[1, 1, 0]), Some(0));

    assert_eq!(flip(&flip(&image, 1).unwrap(), 1).unwrap(), image);

    let small = bin_shrink(&image, &[2, 5, 1]).unwrap();
    assert_eq!(small.geometry().size(), [3, 1, 4]);
    assert_eq!(small.geometry().spacing(), [2.0, 5.0, 1.0]);
    assert_eq!(small.geometry().origin(), [0.5, 2.0, 0.0]);

    let slice = extract_slice(&image, 1, 2).unwrap();
    assert_eq!(slice.geometry().size(), [6, 4]);
    assert_eq!(slice.get(&[3, 1]), image.get(&[3, 2, 1]));
    let mip = maximum_intensity_projection(&image, 2).unwrap();
    assert_eq!(mip.get(&[3, 2]), image.get(&[3, 2, 3]));
    assert!(extract_slice(&image, 3, 0).is_err());
}

#[test]
fn resampling() {
    let image = ramp(&[6, 5]);
    let identity = Affine::identity(2);
    let same = resample(
        &image,
        image.geometry(),
        &identity,
        Interpolation::Linear,
        -1,
    )
    .unwrap();
    assert_eq!(same, image);
    // The transform maps output points to input points.
    let shift = Affine::centered(&[1.0, 0.0, 0.0, 1.0], &[1.0, 0.0], &[0.0, 0.0]).unwrap();
    let moved = resample(&image, image.geometry(), &shift, Interpolation::Linear, -1).unwrap();
    assert_eq!(moved.get(&[0, 0]), image.get(&[1, 0]));
    assert_eq!(moved.get(&[5, 0]), Some(-1));
    let fine = resample_spacing(&image, &[0.5, 0.5], Interpolation::Linear).unwrap();
    assert_eq!(fine.geometry().size(), [12, 10]);
    assert_eq!(fine.get(&[2, 0]), image.get(&[1, 0]));
    assert!(resample_spacing(&image, &[0.0, 1.0], Interpolation::Linear).is_err());
    // A mistyped spacing is refused before any memory is asked for.
    for spacing in [1e-9, 1e-300] {
        let error = resample_spacing(&image, &[spacing, spacing], Interpolation::Linear)
            .unwrap_err()
            .to_string();
        assert!(error.contains("too large"), "{error}");
    }
}
