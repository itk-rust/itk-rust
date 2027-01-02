//! The registration framework. `interop/registration.py` compares it with ITK;
//! these tests hold what must be true without it.

#![allow(clippy::unwrap_used)]

use itk_core::registration_transform::{MatrixTransform, MatrixTransformKind, ParametricTransform};
use itk_core::{Geometry, Image};
use itk_registration::{
    AmoebaOptimizer, FunctionObjective, GradientDescentOptimizer, ImageRegistrationMethod,
    ImageToImageMetric, LbfgsOptimizer, MetricKind, OnePlusOneEvolutionaryOptimizer, Optimizer,
    PowellOptimizer, RegularStepGradientDescentOptimizer, ResolutionLevel,
};

fn blobs(shift: [f64; 2], invert: bool) -> Image<f32> {
    let geometry = Geometry::new(&[48, 40]).unwrap();
    let data = (0..geometry.len())
        .map(|k| {
            let p = geometry.point_of(k);
            let (x, y) = (p[0] - shift[0], p[1] - shift[1]);
            let blob = |cx: f64, cy: f64, w: f64, h: f64| {
                h * (-((x - cx) / w).powi(2) - ((y - cy) / w).powi(2)).exp()
            };
            let v = blob(20.0, 18.0, 9.0, 100.0) + blob(31.0, 24.0, 5.0, 60.0);
            (if invert { 200.0 - v } else { v }) as f32
        })
        .collect();
    Image::new(geometry, data).unwrap()
}

fn level() -> Vec<ResolutionLevel> {
    vec![ResolutionLevel {
        shrink_factor: 1,
        smoothing_sigma: 0.0,
    }]
}

fn recovered(metric: MetricKind, invert: bool) -> Vec<f64> {
    let (fixed, moving) = (blobs([0.0, 0.0], false), blobs([3.0, -2.0], invert));
    let mut t = MatrixTransform::new(MatrixTransformKind::Translation, 2, &[]).unwrap();
    let method = ImageRegistrationMethod {
        metric,
        optimizer: Optimizer::RegularStep(RegularStepGradientDescentOptimizer::default()),
        levels: level(),
        ..ImageRegistrationMethod::default()
    };
    method.execute(&fixed, &moving, &mut t).unwrap();
    t.parameters()
}

#[test]
fn finds_a_shift() {
    for (metric, invert) in [
        (MetricKind::MeanSquares, false),
        (MetricKind::Correlation, false),
        (MetricKind::NeighborhoodCorrelation { radius: 2 }, false),
        (MetricKind::MattesMutualInformation { bins: 20 }, true),
    ] {
        let p = recovered(metric, invert);
        assert!(
            (p[0] - 3.0).abs() < 0.2 && (p[1] + 2.0).abs() < 0.2,
            "{metric:?}: {p:?}"
        );
    }
}

#[test]
fn every_optimizer_finds_the_bottom_of_a_bowl() {
    let bowl = |p: &[f64]| {
        let (x, y) = (p[0] - 1.0, p[1] + 2.0);
        (x * x + 3.0 * y * y, vec![2.0 * x, 6.0 * y])
    };
    for optimizer in [
        Optimizer::GradientDescent(GradientDescentOptimizer {
            learning_rate: 0.2,
            number_of_iterations: 500,
            minimum_convergence_value: -1.0,
            ..GradientDescentOptimizer::default()
        }),
        Optimizer::RegularStep(RegularStepGradientDescentOptimizer {
            number_of_iterations: 500,
            minimum_step_length: 1e-8,
            gradient_magnitude_tolerance: 1e-10,
            minimum_convergence_value: -1.0,
            ..RegularStepGradientDescentOptimizer::default()
        }),
        Optimizer::Lbfgs(LbfgsOptimizer::default()),
        Optimizer::Amoeba(AmoebaOptimizer {
            initial_simplex_delta: vec![1.0, 1.0],
            function_convergence_tolerance: 1e-12,
            ..AmoebaOptimizer::default()
        }),
        Optimizer::Powell(PowellOptimizer::default()),
        Optimizer::OnePlusOne(OnePlusOneEvolutionaryOptimizer {
            number_of_iterations: 5000,
            epsilon: 1e-8,
            ..OnePlusOneEvolutionaryOptimizer::default()
        }),
    ] {
        let mut objective = FunctionObjective::new(&[5.0, 5.0], bowl);
        let result = optimizer.optimize(&mut objective).unwrap();
        let p = &result.position;
        assert!(
            (p[0] - 1.0).abs() < 1e-2 && (p[1] + 2.0).abs() < 1e-2,
            "{optimizer:?}: {p:?}"
        );
    }
}

#[test]
fn refuses_what_it_cannot_do() {
    let image = blobs([0.0, 0.0], false);
    let mattes = MetricKind::MattesMutualInformation { bins: 4 };
    assert!(ImageToImageMetric::new(mattes, &image, &image).is_err());
    let far = MatrixTransform::new(MatrixTransformKind::Translation, 2, &[]).and_then(|mut t| {
        t.set_parameters(&[1000.0, 0.0])?;
        Ok(t)
    });
    let metric = ImageToImageMetric::new(MetricKind::MeanSquares, &image, &image).unwrap();
    assert!(metric.value(&far.unwrap()).is_err());
    let wrong = MatrixTransform::new(MatrixTransformKind::Euler3D, 3, &[]).unwrap();
    assert!(metric.value(&wrong).is_err());
    let mut holed = image.clone();
    holed.data_mut()[0] = f32::NAN;
    assert!(ImageToImageMetric::new(MetricKind::MeanSquares, &holed, &image).is_err());
}
