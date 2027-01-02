//! Drives the registration family of `itk` for `interop/registration.py`.
//!
//! `run_registration OPERATION OUTPUT INPUT... [--key value]...`

use std::collections::HashMap;
use std::process::ExitCode;

use itk::io;
use itk::registration::{
    self, AmoebaOptimizer, ExhaustiveOptimizer, GradientDescentOptimizer, ImageRegistrationMethod,
    LbfgsOptimizer, LineSearch, MetricKind, MetricObjective, Objective,
    OnePlusOneEvolutionaryOptimizer, Optimizer, PowellOptimizer,
    RegularStepGradientDescentOptimizer, ResolutionLevel, Sampling, ScalesEstimator,
};
use itk::registration_interpolate::{Interpolator, SincWindow};
use itk::registration_transform::{BSplineTransform, ParametricTransform};
use itk::{AnyImage, Error, Point, Result, with_image};

struct Arguments {
    inputs: Vec<String>,
    options: HashMap<String, String>,
}

impl Arguments {
    fn input(&self, k: usize) -> Result<&str> {
        self.inputs
            .get(k)
            .map(String::as_str)
            .ok_or_else(|| Error::invalid(format!("input {k} is missing")))
    }

    fn image(&self, k: usize) -> Result<AnyImage> {
        io::read(self.input(k)?)
    }

    fn transform(&self, k: usize) -> Result<Box<dyn ParametricTransform>> {
        io::registration_transform_file::read(self.input(k)?)
    }

    fn text(&self, key: &str, default: &str) -> String {
        self.options
            .get(key)
            .cloned()
            .unwrap_or_else(|| default.to_string())
    }

    fn number(&self, key: &str, default: f64) -> Result<f64> {
        match self.options.get(key) {
            Some(v) => v
                .parse()
                .map_err(|_| Error::invalid(format!("--{key} {v}"))),
            None => Ok(default),
        }
    }

    fn count(&self, key: &str, default: usize) -> Result<usize> {
        Ok(self.number(key, default as f64)? as usize)
    }

    fn list(&self, key: &str) -> Result<Vec<f64>> {
        numbers(&self.text(key, ""))
    }

    /// Points separated by semicolons.
    fn points(&self, key: &str) -> Result<Vec<Point>> {
        self.text(key, "")
            .split(';')
            .filter(|p| !p.is_empty())
            .map(|p| {
                let mut out = [0.0; itk::MAX_DIM];
                for (o, v) in out.iter_mut().zip(numbers(p)?) {
                    *o = v;
                }
                Ok(out)
            })
            .collect()
    }
}

fn numbers(text: &str) -> Result<Vec<f64>> {
    text.split(',')
        .filter(|v| !v.is_empty())
        .map(|v| {
            v.parse()
                .map_err(|_| Error::invalid(format!("{v:?} is not a number")))
        })
        .collect()
}

fn print(name: &str, values: &[f64]) {
    let text: Vec<String> = values.iter().map(|v| format!("{v:e}")).collect();
    println!("{name} {}", text.join(" "));
}

fn metric_kind(a: &Arguments) -> Result<MetricKind> {
    Ok(match a.text("metric", "meansquares").as_str() {
        "meansquares" => MetricKind::MeanSquares,
        "correlation" => MetricKind::Correlation,
        "mattes" => MetricKind::MattesMutualInformation {
            bins: a.count("bins", 50)?,
        },
        "neighborhood" => MetricKind::NeighborhoodCorrelation {
            radius: a.count("radius", 2)?,
        },
        other => return Err(Error::invalid(format!("metric {other}"))),
    })
}

fn interpolator(a: &Arguments) -> Result<Interpolator> {
    let radius = a.count("radius", 3)?;
    let sigma = a.number("sigma", 1.0)?;
    let alpha = a.number("alpha", 1.0)?;
    let window = match a.text("window", "hamming").as_str() {
        "cosine" => SincWindow::Cosine,
        "hamming" => SincWindow::Hamming,
        "welch" => SincWindow::Welch,
        "lanczos" => SincWindow::Lanczos,
        other => return Err(Error::invalid(format!("window {other}"))),
    };
    Ok(match a.text("interpolator", "linear").as_str() {
        "nearest" => Interpolator::NearestNeighbor,
        "linear" => Interpolator::Linear,
        "bspline" => Interpolator::BSpline {
            order: a.count("order", 3)? as u32,
        },
        "sinc" => Interpolator::WindowedSinc { window, radius },
        "gaussian" => Interpolator::Gaussian { sigma, alpha },
        "labelgaussian" => Interpolator::LabelGaussian { sigma, alpha },
        other => return Err(Error::invalid(format!("interpolator {other}"))),
    })
}

/// Maps points, and differentiates and updates a transform read from a file.
fn transform(a: &Arguments) -> Result<()> {
    let mut t = a.transform(0)?;
    if let Some(path) = a.options.get("tfm-out") {
        io::registration_transform_file::write(path, &*t)?;
    }
    let ndim = t.ndim();
    let mut column = Vec::new();
    for p in a.points("points")? {
        print("point", &t.transform_point(&p)[..ndim]);
        t.jacobian(&p, &mut column);
        // Row-major, ndim rows and a column for each parameter.
        let n = t.number_of_parameters();
        let mut dense = vec![0.0; ndim * n];
        for (j, v) in &column {
            for r in 0..ndim {
                dense[r * n + j] += v[r];
            }
        }
        print("jacobian", &dense);
        let spatial = t.spatial_jacobian(&p);
        let spatial: Vec<f64> = (0..ndim)
            .flat_map(|r| spatial[r][..ndim].to_vec())
            .collect();
        print("spatial", &spatial);
    }
    let update = a.list("update")?;
    if !update.is_empty() {
        t.update_parameters(&update, a.number("factor", 1.0)?)?;
        print("updated", &t.parameters());
    }
    Ok(())
}

fn interpolate(a: &Arguments) -> Result<()> {
    let method = interpolator(a)?;
    let image = a.image(0)?;
    let points = a.points("indices")?;
    with_image!(&image, i => {
        let prepared = method.prepare(i)?;
        let values: Vec<f64> = points
            .iter()
            .map(|p| prepared.evaluate(p).unwrap_or(f64::NAN))
            .collect();
        print("values", &values);
    });
    Ok(())
}

fn metric(a: &Arguments) -> Result<()> {
    let kind = metric_kind(a)?;
    let (fixed, moving) = (a.image(0)?, a.image(1)?);
    let t = a.transform(2)?;
    let mut metric = with_image!(&fixed, f => with_image!(&moving, m =>
        registration::ImageToImageMetric::new(kind, f, m)))?;
    if a.count("gradient-filter", 0)? != 0 {
        metric.use_moving_image_gradient_filter()?;
    }
    if let Some(path) = a.options.get("fixed-transform") {
        metric.set_fixed_transform(io::registration_transform_file::read(path)?)?;
    }
    if let Some(path) = a.options.get("fixed-mask") {
        metric.set_fixed_mask(io::read(path)?.cast());
    }
    if let Some(path) = a.options.get("moving-mask") {
        metric.set_moving_mask(io::read(path)?.cast());
    }
    let result = metric.value_and_derivative(&*t)?;
    print("value", &[result.value]);
    print("derivative", &result.derivative);
    print("valid", &[result.valid_points as f64]);
    Ok(())
}

fn scales_estimator(a: &Arguments) -> Result<ScalesEstimator> {
    Ok(match a.text("estimator", "physicalshift").as_str() {
        "physicalshift" => ScalesEstimator::PhysicalShift,
        "indexshift" => ScalesEstimator::IndexShift,
        "jacobian" => ScalesEstimator::Jacobian,
        other => return Err(Error::invalid(format!("estimator {other}"))),
    })
}

fn optimizer(a: &Arguments) -> Result<Optimizer> {
    let scales = a.list("scales")?;
    let scales = (!scales.is_empty()).then_some(scales);
    let name = a.text("optimizer", "gradient");
    let mut descent = GradientDescentOptimizer {
        learning_rate: a.number("learning-rate", 1.0)?,
        number_of_iterations: a.count("iterations", 100)?,
        minimum_convergence_value: a.number("minimum-convergence", 1e-8)?,
        convergence_window_size: a.count("window", 50)?,
        scales: scales.clone(),
        estimate_learning_rate_once: a.count("once", 1)? != 0,
        estimate_learning_rate_at_each_iteration: a.count("each", 0)? != 0,
        maximum_step_size: a.number("maximum-step", 0.0)?,
        line_search: None,
    };
    Ok(match name.as_str() {
        "gradient" => Optimizer::GradientDescent(descent),
        "linesearch" | "conjugate" => {
            descent.line_search = Some(LineSearch {
                conjugate: name == "conjugate",
                ..LineSearch::default()
            });
            Optimizer::GradientDescent(descent)
        }
        "regularstep" => Optimizer::RegularStep(RegularStepGradientDescentOptimizer {
            learning_rate: descent.learning_rate,
            minimum_step_length: a.number("minimum-step", 1e-4)?,
            relaxation_factor: a.number("relaxation", 0.5)?,
            gradient_magnitude_tolerance: a.number("gradient-tolerance", 1e-4)?,
            number_of_iterations: descent.number_of_iterations,
            minimum_convergence_value: descent.minimum_convergence_value,
            convergence_window_size: descent.convergence_window_size,
            scales,
        }),
        "lbfgs" => Optimizer::Lbfgs(LbfgsOptimizer {
            number_of_iterations: descent.number_of_iterations,
            ..LbfgsOptimizer::default()
        }),
        "amoeba" => Optimizer::Amoeba(AmoebaOptimizer {
            number_of_iterations: descent.number_of_iterations,
            ..AmoebaOptimizer::default()
        }),
        "powell" => Optimizer::Powell(PowellOptimizer {
            number_of_iterations: descent.number_of_iterations,
            ..PowellOptimizer::default()
        }),
        "oneplusone" => Optimizer::OnePlusOne(OnePlusOneEvolutionaryOptimizer {
            number_of_iterations: descent.number_of_iterations,
            ..OnePlusOneEvolutionaryOptimizer::default()
        }),
        other => return Err(Error::invalid(format!("optimizer {other}"))),
    })
}

/// Builds a B-spline transform from its domain and writes it.
fn bspline(a: &Arguments) -> Result<()> {
    let t = BSplineTransform::new(
        &a.list("origin")?,
        &a.list("dimensions")?,
        &a.list("mesh")?
            .iter()
            .map(|&m| m as usize)
            .collect::<Vec<_>>(),
        &a.list("direction")?,
    )?;
    print("fixed", &t.fixed_parameters());
    Ok(())
}

/// Reads a transform file as one affine map and maps points with it.
fn affine(a: &Arguments) -> Result<()> {
    let map = io::transform_file::read(a.input(0)?)?;
    for p in a.points("points")? {
        print("point", &map.apply(&p)[..a.count("dimension", 3)?]);
    }
    Ok(())
}

/// Runs an optimizer on a metric, without a registration method around it.
fn optimize(a: &Arguments) -> Result<()> {
    let kind = metric_kind(a)?;
    let (fixed, moving) = (a.image(0)?, a.image(1)?);
    let mut t = a.transform(2)?;
    let metric = with_image!(&fixed, f => with_image!(&moving, m =>
        registration::ImageToImageMetric::new(kind, f, m)))?;
    let estimator = scales_estimator(a)?;
    let moving_geometry = with_image!(&moving, m => m.geometry().clone());
    let mut objective = MetricObjective::new(&metric, &mut *t, estimator);
    objective.set_moving_geometry(moving_geometry);
    if a.count("print-scales", 0)? != 0
        && let Some(scales) = objective.estimate_scales()?
    {
        print("scales", &scales);
    }
    let steps = a.list("steps")?;
    if !steps.is_empty() {
        let search = ExhaustiveOptimizer {
            number_of_steps: steps.iter().map(|&s| s as usize).collect(),
            step_length: a.number("step-length", 1.0)?,
            scales: a.list("scales")?,
        };
        let result = search.optimize(&mut objective)?;
        print("minimum", &[result.minimum]);
        print("maximum", &[result.maximum]);
        print("position", &result.minimum_position);
        print("maximum-position", &result.maximum_position);
        print("values", &result.values);
        return Ok(());
    }
    let result = optimizer(a)?.optimize(&mut objective)?;
    print("position", &result.position);
    print("value", &[result.value]);
    print("iterations", &[result.iterations as f64]);
    println!("stop {}", result.stop as u32);
    Ok(())
}

fn register(a: &Arguments) -> Result<()> {
    let (fixed, moving) = (a.image(0)?, a.image(1)?);
    let mut t = a.transform(2)?;
    let mut method = ImageRegistrationMethod {
        metric: metric_kind(a)?,
        optimizer: optimizer(a)?,
        scales_estimator: scales_estimator(a)?,
        use_moving_image_gradient_filter: a.count("gradient-filter", 0)? != 0,
        ..ImageRegistrationMethod::default()
    };
    let shrink = a.list("shrink")?;
    if !shrink.is_empty() {
        let sigmas = a.list("sigmas")?;
        method.levels = shrink
            .iter()
            .zip(&sigmas)
            .map(|(&s, &sigma)| ResolutionLevel {
                shrink_factor: s as usize,
                smoothing_sigma: sigma,
            })
            .collect();
    }
    match a.text("sampling", "all").as_str() {
        "all" => method.sampling = Sampling::All,
        "regular" => {
            method.sampling = Sampling::Regular {
                percentage: a.number("percentage", 0.5)?,
            }
        }
        "random" => {
            method.sampling = Sampling::Random {
                percentage: a.number("percentage", 0.5)?,
                seed: a.count("seed", 1)? as u64,
            }
        }
        other => return Err(Error::invalid(format!("sampling {other}"))),
    }
    if let Some(path) = a.options.get("initial") {
        method.moving_initial_transform = Some(io::registration_transform_file::read(path)?);
    }
    if let Some(path) = a.options.get("fixed-initial") {
        method.fixed_initial_transform = Some(io::registration_transform_file::read(path)?);
    }
    let summary = with_image!(&fixed, f => with_image!(&moving, m =>
        method.execute(f, m, &mut *t)))?;
    print("position", &t.parameters());
    print("value", &[summary.value]);
    print("iterations", &[summary.iterations as f64]);
    Ok(())
}

fn run(operation: &str, a: &Arguments) -> Result<()> {
    match operation {
        "transform" => transform(a),
        "interpolate" => interpolate(a),
        "metric" => metric(a),
        "bspline" => bspline(a),
        "affine" => affine(a),
        "optimize" => optimize(a),
        "register" => register(a),
        other => Err(Error::invalid(format!("unknown operation {other}"))),
    }
}

fn main() -> ExitCode {
    let mut raw = std::env::args().skip(1);
    // The output path is not used: every result is printed.
    let (Some(operation), Some(_)) = (raw.next(), raw.next()) else {
        eprintln!("usage: run_registration OPERATION OUTPUT INPUT... [--key value]...");
        return ExitCode::FAILURE;
    };
    let mut a = Arguments {
        inputs: Vec::new(),
        options: HashMap::new(),
    };
    while let Some(argument) = raw.next() {
        match argument.strip_prefix("--") {
            Some(key) => {
                let value = raw.next().unwrap_or_default();
                a.options.insert(key.to_string(), value);
            }
            None => a.inputs.push(argument),
        }
    }
    match run(&operation, &a) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}
