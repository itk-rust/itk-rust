//! Tests of the math, comparison, noise, colour, and intensity filters.
//! `interop/pixelmath.py` compares them with ITK.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

use itk_core::{Geometry, Image};
use itk_filter::*;

fn line<T: itk_core::Pixel>(data: &[T]) -> Image<T> {
    Image::new(Geometry::new(&[data.len()]).unwrap(), data.to_vec()).unwrap()
}

fn shifted<T: itk_core::Pixel>(data: &[T]) -> Image<T> {
    let geometry = Geometry::new(&[data.len()])
        .unwrap()
        .with_origin(&[1.0])
        .unwrap();
    Image::new(geometry, data.to_vec()).unwrap()
}

#[test]
fn integer_results_round_and_saturate() {
    let image = line(&[-32768i16, -3, 0, 2, 200]);
    assert_eq!(abs::<_, i16>(&image).data(), [32767, 3, 0, 2, 200]);
    assert_eq!(square::<_, u8>(&image).data(), [255, 9, 0, 4, 255]);
    assert_eq!(sqrt::<_, i16>(&image).data(), [0, 0, 0, 1, 14]);
    assert_eq!(log::<_, i16>(&image).data(), [0, 0, -32768, 1, 5]);
    assert_eq!(not(&image).data(), [0, 0, 1, 0, 0]);
    let i8s = line(&[i8::MIN, -1, 5]);
    assert_eq!(abs::<_, i8>(&i8s).data(), [127, 1, 5]);
}

#[test]
fn a_half_rounds_upwards() {
    let image = line(&[-2.5f32, -0.5, 0.5, 2.5, 3e9, f32::INFINITY]);
    assert_eq!(
        round::<_, f32>(&image).data(),
        [-2.0, 0.0, 1.0, 3.0, 3e9, f32::INFINITY]
    );
    assert_eq!(
        round::<_, f64>(&line(&[0.499_999_999_999_999_94])).data(),
        [0.0]
    );
}

#[test]
fn division() {
    let a = line(&[-7i32, 7, 7, i32::MIN]);
    let b = line(&[2i32, -2, 0, -1]);
    assert_eq!(divide(&a, &b).unwrap().data(), [-3, -3, i32::MAX, i32::MAX]);
    assert_eq!(modulus(&a, &b).unwrap().data(), [-1, 1, i32::MAX, 0]);
    let tiny = line(&[1e-9f32, 2e-8]);
    let q = divide(&line(&[1.0f32, 1.0]), &tiny).unwrap();
    assert_eq!(q.data()[0], f32::MAX);
    assert!((q.data()[1] - 5e7).abs() < 1.0);
}

#[test]
fn bitwise_logic() {
    let a = line(&[-1i8, 6, 0]);
    let b = line(&[3i8, 3, 0]);
    assert_eq!(and(&a, &b).unwrap().data(), [3, 2, 0]);
    assert_eq!(or(&a, &b).unwrap().data(), [-1, 7, 0]);
    assert_eq!(xor(&a, &b).unwrap().data(), [-4, 5, 0]);
}

#[test]
fn several_images() {
    let a = line(&[3.0f32, -1.0]);
    let b = line(&[4.0f32, -5.0]);
    let c = line(&[12.0f32, -2.0]);
    let all = [&a, &b, &c];
    assert_eq!(
        ternary_magnitude::<_, f32>(&a, &b, &c).unwrap().data()[0],
        13.0
    );
    assert_eq!(nary_add::<_, f32>(&all).unwrap().data(), [19.0, -8.0]);
    assert_eq!(nary_maximum(&all).unwrap().data(), [12.0, -1.0]);
    assert_eq!(vector_magnitude::<_, f64>(&all).unwrap().data()[0], 13.0);
    assert!(nary_add::<f32, f32>(&[]).is_err());
    assert!(vector_magnitude::<f32, f32>(&[]).is_err());
}

#[test]
fn images_must_share_a_grid() {
    let a = line(&[1u8, 2]);
    let b = shifted(&[1u8, 2]);
    assert!(maximum(&a, &b).is_err());
    assert!(atan2::<_, f32>(&a, &b).is_err());
    assert!(ternary_add::<_, u8>(&a, &a, &b).is_err());
    assert!(nary_add::<_, u8>(&[&a, &b]).is_err());
    assert!(rgb_to_luminance::<_, u8>(&a, &b, &a).is_err());
    assert!(mask_negated(&a, &b, 0, 0).is_err());
    assert!(checker_board(&a, &b, &[1]).is_err());
    assert!(similarity_index(&a, &b).is_err());
    assert!(staple::<_, f32>(&[&a, &b], 1, 10, 1.0).is_err());
}

#[test]
fn intensity_maps() {
    let image = line(&[0i16, 10, 20]);
    let s = sigmoid(&image, 1e-3, 10.0, 0u8, 200u8);
    assert_eq!(s.data(), [0, 100, 200]);
    let n = normalize_to_constant::<_, f64>(&image, 1.0).unwrap();
    assert_eq!(n.data(), [0.0, 1.0 / 3.0, 2.0 / 3.0]);
    assert!(normalize_to_constant::<_, f32>(&line(&[1i16, -1]), 1.0).is_err());
    assert!(normalize_to_constant::<_, f32>(&image, f64::NAN).is_err());
    let mask = line(&[0u8, 2, 1]);
    assert_eq!(
        mask_negated(&image, &mask, 2, -1).unwrap().data(),
        [-1, 10, -1]
    );
    assert_eq!(
        mask_with_value(&image, &mask, 2, -1).unwrap().data(),
        [0, -1, 20]
    );
}

#[test]
fn histogram_matching_undoes_a_linear_change() {
    let geometry = Geometry::new(&[101]).unwrap();
    let reference = Image::from_fn(geometry.clone(), |i| i[0] as f64).unwrap();
    let source = reference.map(|v| 3.0 * v + 40.0);
    let matched = histogram_matching(&source, &reference, 1024, 7, false).unwrap();
    for (m, r) in matched.data().iter().zip(reference.data()) {
        assert!((m - r).abs() < 0.2, "{m} {r}");
    }
    assert!(histogram_matching(&source, &reference, 0, 1, true).is_err());
    assert!(histogram_matching(&line(&[f32::NAN]), &line(&[1.0]), 4, 1, true).is_err());
    assert!(histogram_matching(&line(&[0.0, 1e300]), &line(&[0.0, 1.0]), 4, 1, true).is_err());
}

#[test]
fn checker_board_and_overlap() {
    let a = line(&[0u8; 7]);
    let b = line(&[1u8; 7]);
    // Blocks of 7 / 3 = 2 pixels.
    assert_eq!(
        checker_board(&a, &b, &[3]).unwrap().data(),
        [0, 0, 1, 1, 0, 0, 1]
    );
    for bad in [&[0][..], &[8], &[1, 1]] {
        assert!(checker_board(&a, &b, bad).is_err());
    }
    let x = line(&[1u8, 1, 0, 0]);
    let y = line(&[0i16, -1, 5, 0]);
    assert_eq!(similarity_index(&x, &y).unwrap(), 0.5);
    assert_eq!(similarity_index(&a, &a).unwrap(), 0.0);
}

#[test]
fn staple_agrees_with_unanimous_raters() {
    let a = line(&[1u8, 1, 0, 0]);
    let result = staple::<_, f64>(&[&a, &a, &a], 1, 100, 1.0).unwrap();
    assert_eq!(result.probability.data(), [1.0, 1.0, 0.0, 0.0]);
    assert_eq!(result.sensitivity, [1.0; 3]);
    assert_eq!(result.specificity, [1.0; 3]);
    assert_eq!(result.iterations, 1);
    assert!(staple::<_, f64>(&[&a], 1, 0, 1.0).is_err());
    assert!(staple::<_, f64>(&[&a], 7, 10, 1.0).is_err());
    assert!(staple::<_, f64>(&[&a], 1, 10, 3.0).is_err());
    assert!(staple::<u8, f64>(&[], 1, 10, 1.0).is_err());
}

#[test]
fn noise_is_repeatable_and_has_the_asked_spread() {
    // Several chunks, so that several processors take part.
    let image = Image::filled(Geometry::new(&[300, 200]).unwrap(), 100.0f32).unwrap();
    let noisy = additive_gaussian_noise(&image, 5.0, 3.0, 7).unwrap();
    assert_eq!(noisy, additive_gaussian_noise(&image, 5.0, 3.0, 7).unwrap());
    assert_ne!(noisy, additive_gaussian_noise(&image, 5.0, 3.0, 8).unwrap());
    for (result, mean, sigma) in [
        (noisy, 105.0, 3.0),
        (shot_noise(&image, 1.0, 1).unwrap(), 100.0, 10.0),
        (speckle_noise(&image, 0.2, 2).unwrap(), 100.0, 20.0),
        (speckle_noise(&image, 1e-6, 2).unwrap(), 100.0, 1e-4),
    ] {
        let s = statistics(&result);
        assert!((s.mean - mean).abs() < 0.03 * sigma, "{s:?}");
        assert!((s.variance.sqrt() / sigma - 1.0).abs() < 0.05, "{s:?}");
    }
    assert_eq!(speckle_noise(&image, 0.0, 2).unwrap(), image);
    let spotted = salt_and_pepper_noise(&image, 0.2, 255.0, 0.0, 3).unwrap();
    let changed = spotted.data().iter().filter(|&&v| v != 100.0).count();
    assert!((11_500..12_500).contains(&changed), "{changed}");
}

#[test]
fn noise_stays_in_range_and_refuses_bad_settings() {
    let image = line(&[0u8, 255]);
    let all = salt_and_pepper_noise(&image, 1.0, 9, 9, 0).unwrap();
    assert_eq!(all.data(), [9, 9]);
    assert_eq!(shot_noise(&line(&[0u8]), 1.0, 0).unwrap().data(), [0]);
    assert!(
        additive_gaussian_noise(&image, 1000.0, 1.0, 0)
            .unwrap()
            .data()
            .iter()
            .all(|&v| v == 255)
    );
    assert!(additive_gaussian_noise(&image, 0.0, -1.0, 0).is_err());
    assert!(additive_gaussian_noise(&image, f64::NAN, 1.0, 0).is_err());
    assert!(salt_and_pepper_noise(&image, 1.5, 1, 0, 0).is_err());
    assert!(shot_noise(&image, 0.0, 0).is_err());
    assert!(speckle_noise(&image, f64::INFINITY, 0).is_err());
}

#[test]
fn colours() {
    let image = line(&[10i16, 15, 20]);
    let [r, g, b] = scalar_to_rgb_colormap(&image, Colormap::Cool, None).unwrap();
    assert_eq!(r.data(), [0, 128, 255]);
    assert_eq!(g.data(), [255, 128, 0]);
    assert_eq!(b.data(), [255, 255, 255]);
    let [r, ..] = scalar_to_rgb_colormap(&image, Colormap::Grey, Some((0.0, 20.0))).unwrap();
    assert_eq!(r.data(), [128, 191, 255]);
    assert!(scalar_to_rgb_colormap(&image, Colormap::Grey, Some((1.0, 1.0))).is_err());
    for colormap in Colormap::ALL {
        assert!(scalar_to_rgb_colormap(&image, colormap, None).is_ok());
    }
}
