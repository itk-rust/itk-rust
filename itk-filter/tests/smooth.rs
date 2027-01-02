//! Tests of the smoothing, gradient, and feature filters. They check values
//! that follow from the definitions; `interop/smooth.py` compares with ITK.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

use itk_core::{Geometry, Image, Pixel};
use itk_filter::*;

fn image<T: Pixel>(size: &[usize], value: impl Fn(&[usize]) -> T) -> Image<T> {
    let geometry = Geometry::new(size).unwrap();
    Image::from_fn(geometry, |i| value(&i[..size.len()])).unwrap()
}

fn assert_close(got: &[f32], want: &[f32], tolerance: f32) {
    assert_eq!(got.len(), want.len());
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!((g - w).abs() <= tolerance, "pixel {k}: {g}, not {w}");
    }
}

#[test]
fn smoothing_leaves_a_constant_image_alone() {
    let flat = image(&[9, 8, 7], |_| 100i16);
    let want = vec![100.0; flat.data().len()];
    let discrete = discrete_gaussian(&flat, &[2.0], &DiscreteGaussianOptions::default()).unwrap();
    let diffusion = AnisotropicDiffusion::default();
    for out in [
        smoothing_recursive_gaussian(&flat, &[1.5]).unwrap(),
        discrete,
        binomial_blur(&flat, 3).unwrap(),
        bilateral(&flat, &[1.0], 10.0).unwrap(),
        gradient_anisotropic_diffusion(&flat, &diffusion).unwrap(),
        curvature_anisotropic_diffusion(&flat, &diffusion).unwrap(),
        curvature_flow(&flat, 3, 0.05, true).unwrap(),
        min_max_curvature_flow(&flat, 3, 0.05, 2).unwrap(),
        laplacian_sharpening(&flat, true).unwrap(),
    ] {
        assert_close(out.data(), &want, 1e-3);
    }
}

#[test]
fn recursive_derivatives_of_a_ramp() {
    // 3 per pixel, pixels 2 mm apart: 1.5 per millimetre.
    let geometry = Geometry::new(&[40, 5])
        .unwrap()
        .with_spacing(&[2.0, 1.0])
        .unwrap();
    let ramp = Image::from_fn(geometry, |i| 3.0 * i[0] as f32).unwrap();
    let first = recursive_gaussian(&ramp, 0, 4.0, GaussianOrder::First, false).unwrap();
    assert!((first.data()[20] - 3.0).abs() < 1e-2);
    let gradient = gradient_recursive_gaussian(&ramp, 4.0, false).unwrap();
    assert!((gradient[0].data()[20] - 1.5).abs() < 1e-2);
    assert!(gradient[1].data()[20].abs() < 1e-3);
    let magnitude = gradient_magnitude_recursive_gaussian(&ramp, 4.0, false).unwrap();
    assert!((magnitude.data()[20] - 1.5).abs() < 1e-2);
    let second = recursive_gaussian(&ramp, 0, 4.0, GaussianOrder::Second, false).unwrap();
    assert!(second.data()[20].abs() < 1e-2);
}

#[test]
fn unusable_parameters_are_refused() {
    let small = image(&[3, 8], |_| 0u8);
    assert!(smoothing_recursive_gaussian(&small, &[1.0]).is_err());
    let flat = image(&[8, 8], |_| 0u8);
    for sigma in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e9] {
        assert!(smoothing_recursive_gaussian(&flat, &[sigma]).is_err());
    }
    assert!(smoothing_recursive_gaussian(&flat, &[1.0, 1.0, 1.0]).is_err());
    assert!(recursive_gaussian(&flat, 2, 1.0, GaussianOrder::Zero, false).is_err());
    assert!(gaussian_operator(-1.0, 0.01, 32).is_err());
    assert!(derivative_operator(1000).is_err());
    assert!(bilateral(&flat, &[1.0], 0.0).is_err());
    assert!(noise(&flat, 0).is_err());
    assert!(noise(&flat, usize::MAX).is_err());
    assert!(difference_of_gaussians_gradient(&flat, 0).is_err());
    assert!(vector_gradient_magnitude::<u8>(&[], true, true).is_err());
    let other = image(&[8, 9], |_| 0u8);
    assert!(vector_gradient_magnitude(&[flat.clone(), other], true, true).is_err());
    assert!(gradient_vector_flow(std::slice::from_ref(&flat), 1, 0.0).is_err());
}

#[test]
fn gaussian_and_derivative_operators() {
    for variance in [0.5, 4.0, 400.0] {
        let kernel = gaussian_operator(variance, 0.001, 200).unwrap();
        assert!((kernel.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(kernel.iter().rev().eq(kernel.iter()));
    }
    assert_eq!(derivative_operator(1).unwrap(), [-0.5, 0.0, 0.5]);
    assert_eq!(derivative_operator(2).unwrap(), [1.0, -2.0, 1.0]);
    // The derivative of an increasing ramp is positive.
    let ramp = image(&[32], |i| 2.0 * i[0] as f32);
    let options = DiscreteGaussianOptions {
        maximum_error: 1e-6,
        ..DiscreteGaussianOptions::default()
    };
    let out = discrete_gaussian_derivative(&ramp, &[2.0], &[1], false, &options).unwrap();
    assert!((out.data()[16] - 2.0).abs() < 1e-2, "{}", out.data()[16]);
    assert!((derivative(&ramp, 0, 1, true).unwrap().data()[16] - 2.0).abs() < 1e-6);
}

#[test]
fn binomial_blur_of_an_impulse() {
    let impulse = image(&[5], |i| if i[0] == 2 { 4.0f32 } else { 0.0 });
    assert_eq!(
        binomial_blur(&impulse, 1).unwrap().data(),
        [0.0, 1.0, 2.0, 1.0, 0.0]
    );
}

#[test]
fn sobel_and_neighborhood_operator_on_a_ramp() {
    let ramp = image(&[6, 5], |i| 5 * i[0] as i32);
    assert_eq!(sobel_edge_detection(&ramp).unwrap().data()[14], 40.0);
    // The weight at +1 along x picks up the next pixel.
    let mut kernel = [0.0; 9];
    kernel[5] = 1.0;
    let shifted = neighborhood_operator(&ramp, &[1, 1], &kernel).unwrap();
    assert_eq!(shifted.data()[0..6], [5.0, 10.0, 15.0, 20.0, 25.0, 25.0]);
}

#[test]
fn unsharp_mask_without_effect() {
    let step = image(&[16, 16], |i| if i[0] < 8 { 10u8 } else { 200 });
    assert_eq!(unsharp_mask(&step, &[1.0], 0.0, 0.0).unwrap(), step);
    assert_eq!(unsharp_mask(&step, &[1.0], 2.0, 1000.0).unwrap(), step);
    let sharp = unsharp_mask(&step, &[1.0], 2.0, 0.0).unwrap();
    assert_eq!(sharp.data()[7], 0);
    assert_eq!(sharp.data()[8], 255);
}

#[test]
fn edges_of_a_step() {
    let signed = image(&[5], |i| [-3i8, -1, 2, 3, 4][i[0]]);
    assert_eq!(zero_crossing(&signed).unwrap().data(), [0, 1, 0, 0, 0]);

    let step = image(&[20, 12], |i| if i[0] < 10 { 0.0f32 } else { 100.0 });
    let options = CannyOptions {
        variance: 1.0,
        lower_threshold: 5.0,
        upper_threshold: 10.0,
        ..CannyOptions::default()
    };
    let edges = canny_edge_detection(&step, &options).unwrap();
    let row = &edges.data()[20 * 6..20 * 7];
    assert_eq!(row.iter().map(|&v| u32::from(v)).sum::<u32>(), 1);
    assert!(row[9] == 1 || row[10] == 1);
}

#[test]
fn contour_of_a_square() {
    let square = image(&[6, 6], |i| {
        u8::from((1..5).contains(&i[0]) && (1..5).contains(&i[1]))
    });
    let contour = simple_contour_extractor(&square, 1, 0, 1).unwrap();
    assert_eq!(contour.data().iter().filter(|&&v| v == 1).count(), 12);
    assert_eq!(contour.data()[2 * 6 + 2], 0);
    assert_eq!(noise(&square, 1).unwrap().data()[2 * 6 + 2], 0.0);
}

#[test]
fn edge_preserving_filters_keep_a_step() {
    let step = image(&[12, 12], |i| if i[0] < 6 { 0.0f32 } else { 1000.0 });
    for out in [
        bilateral(&step, &[2.0], 10.0).unwrap(),
        // A straight edge has no curvature.
        curvature_flow(&step, 5, 0.05, true).unwrap(),
    ] {
        assert_close(out.data(), step.data(), 1e-3);
    }
}

#[test]
fn a_bright_line_is_a_tube() {
    let line = image(&[17, 17, 9], |i| {
        let square = |c: usize| (c as f32 - 8.0).powi(2);
        100.0 * (-(square(i[0]) + square(i[1])) / 8.0).exp()
    });
    let steps = SigmaSteps {
        minimum: 1.0,
        maximum: 3.0,
        steps: 3,
        ..SigmaSteps::default()
    };
    let out = multi_scale_hessian_based_measure(&line, &steps, true, |hessian| {
        hessian_to_objectness_measure(hessian, &Objectness::default())
    })
    .unwrap();
    let at = |x: usize, y: usize| out.measure.data()[x + 17 * (y + 17 * 4)];
    assert!(at(8, 8) > 0.0);
    assert!(at(8, 8) > 10.0 * at(1, 1));
    let hessian = hessian_recursive_gaussian(&line, 2.0, false).unwrap();
    let vesselness = hessian_3d_to_vesselness_measure(&hessian, 0.5, 2.0).unwrap();
    assert!(vesselness.data()[8 + 17 * (8 + 17 * 4)] > 0.0);
}

#[test]
fn vector_filters() {
    let x = image(&[9, 9], |i| 3.0 * i[0] as f32);
    let y = image(&[9, 9], |i| 4.0 * i[1] as f32);
    let parts = [x, y];
    let frobenius = vector_gradient_magnitude(&parts, false, true).unwrap();
    assert_eq!(frobenius.data()[40], 5.0);
    // The larger eigenvalue of J^T J less the smaller: 16 - 9.
    let principal = vector_gradient_magnitude(&parts, true, true).unwrap();
    assert_eq!(principal.data()[40], 7.0);

    assert_eq!(gradient_vector_flow(&parts, 0, 200.0).unwrap(), parts);
    let options = AnisotropicDiffusion {
        iterations: 0,
        ..AnisotropicDiffusion::default()
    };
    assert_eq!(
        vector_gradient_anisotropic_diffusion(&parts, &options).unwrap(),
        parts
    );

    let difference = difference_of_gaussians_gradient(&parts[0], 2).unwrap();
    assert_eq!(difference[0].data()[40], 12.0);
    assert_eq!(difference[0].data()[37], 0.0);
    assert_eq!(difference[1].data()[40], 0.0);
}
