//! Runs one smoothing or feature filter on image files, for
//! `interop/smooth.py`.
//!
//! ```text
//! run_smooth OPERATION OUTPUT INPUT... [--key value]...
//! ```

use std::collections::HashMap;
use std::process::ExitCode;
use std::str::FromStr;

use itk::filter::{self, AnisotropicDiffusion, DiscreteGaussianOptions, GaussianOrder};
use itk::{AnyImage, Error, Image, Pixel, Result, with_image};

/// The `--key value` pairs of the command line.
struct Options(HashMap<String, String>);

impl Options {
    fn get<T: FromStr>(&self, key: &str, default: T) -> Result<T> {
        match self.0.get(key) {
            None => Ok(default),
            Some(text) => text
                .parse()
                .map_err(|_| Error::invalid(format!("bad --{key} {text}"))),
        }
    }

    fn list<T: FromStr>(&self, key: &str) -> Result<Vec<T>> {
        let Some(text) = self.0.get(key) else {
            return Err(Error::invalid(format!("missing --{key}")));
        };
        text.split(',')
            .map(|v| {
                v.parse()
                    .map_err(|_| Error::invalid(format!("bad --{key} {text}")))
            })
            .collect()
    }

    fn flag(&self, key: &str, default: bool) -> Result<bool> {
        Ok(self.get(key, u8::from(default))? != 0)
    }
}

fn component(images: Vec<Image<f32>>, options: &Options) -> Result<Image<f32>> {
    let k = options.get("component", 0)?;
    images
        .into_iter()
        .nth(k)
        .ok_or_else(|| Error::invalid(format!("no component {k}")))
}

fn diffusion(options: &Options) -> Result<AnisotropicDiffusion> {
    let default = AnisotropicDiffusion::default();
    Ok(AnisotropicDiffusion {
        iterations: options.get("iterations", default.iterations)?,
        time_step: options.get("time-step", default.time_step)?,
        conductance: options.get("conductance", default.conductance)?,
        conductance_update_interval: options
            .get("interval", default.conductance_update_interval)?,
        use_image_spacing: options.flag("use-spacing", default.use_image_spacing)?,
    })
}

fn gaussian_options(options: &Options) -> Result<DiscreteGaussianOptions> {
    let default = DiscreteGaussianOptions::default();
    Ok(DiscreteGaussianOptions {
        maximum_error: options.get("max-error", default.maximum_error)?,
        maximum_kernel_width: options.get("max-width", default.maximum_kernel_width)?,
        use_image_spacing: options.flag("use-spacing", default.use_image_spacing)?,
    })
}

fn objectness(options: &Options) -> Result<filter::Objectness> {
    let default = filter::Objectness::default();
    Ok(filter::Objectness {
        alpha: options.get("alpha", default.alpha)?,
        beta: options.get("beta", default.beta)?,
        gamma: options.get("gamma", default.gamma)?,
        object_dimension: options.get("dimension", default.object_dimension)?,
        bright_object: options.flag("bright", default.bright_object)?,
        scale_objectness_measure: options.flag("scale", default.scale_objectness_measure)?,
    })
}

fn run<T: Pixel>(operation: &str, image: &Image<T>, options: &Options) -> Result<AnyImage>
where
    AnyImage: From<Image<T>>,
{
    let o = options;
    let spacing = |default| o.flag("use-spacing", default);
    let normalize = || o.flag("normalize", false);
    let sigma = || o.get("sigma", 1.0);
    let sigmas = || {
        if o.0.contains_key("sigma") {
            o.list("sigma")
        } else {
            Ok(vec![1.0])
        }
    };
    let out: AnyImage = match operation {
        "mean" => filter::mean(image, o.get("radius", 1)?)?.into(),
        "median" => filter::median(image, o.get("radius", 1)?)?.into(),
        "gradient" => component(filter::gradient(image)?, o)?.into(),
        "gradient_magnitude" => filter::gradient_magnitude(image, 0.0)?.into(),
        "laplacian" => filter::laplacian(image)?.into(),
        "recursive_gaussian" => {
            let order = match o.get("order", 0)? {
                0 => GaussianOrder::Zero,
                1 => GaussianOrder::First,
                _ => GaussianOrder::Second,
            };
            let axis = o.get("axis", 0)?;
            filter::recursive_gaussian(image, axis, sigma()?, order, normalize()?)?.into()
        }
        "smoothing_recursive_gaussian" => {
            filter::smoothing_recursive_gaussian(image, &sigmas()?)?.into()
        }
        "gradient_recursive_gaussian" => component(
            filter::gradient_recursive_gaussian(image, sigma()?, normalize()?)?,
            o,
        )?
        .into(),
        "gradient_magnitude_recursive_gaussian" => {
            filter::gradient_magnitude_recursive_gaussian(image, sigma()?, normalize()?)?.into()
        }
        "laplacian_recursive_gaussian" => {
            filter::laplacian_recursive_gaussian(image, sigma()?, normalize()?)?.into()
        }
        "hessian_recursive_gaussian" => component(
            filter::hessian_recursive_gaussian(image, sigma()?, normalize()?)?,
            o,
        )?
        .into(),
        "discrete_gaussian" => {
            filter::discrete_gaussian(image, &o.list("variance")?, &gaussian_options(o)?)?.into()
        }
        "discrete_gaussian_derivative" => filter::discrete_gaussian_derivative(
            image,
            &o.list("variance")?,
            &o.list("order")?,
            normalize()?,
            &gaussian_options(o)?,
        )?
        .into(),
        "binomial_blur" => filter::binomial_blur(image, o.get("repetitions", 1)?)?.into(),
        "derivative" => {
            filter::derivative(image, o.get("axis", 0)?, o.get("order", 1)?, spacing(true)?)?.into()
        }
        "neighborhood_operator" => {
            filter::neighborhood_operator(image, &o.list("radius")?, &o.list("kernel")?)?.into()
        }
        "sobel" => filter::sobel_edge_detection(image)?.into(),
        "laplacian_sharpening" => filter::laplacian_sharpening(image, spacing(true)?)?.into(),
        "unsharp_mask" => filter::unsharp_mask(
            image,
            &sigmas()?,
            o.get("amount", 0.5)?,
            o.get("threshold", 0.0)?,
        )?
        .into(),
        "zero_crossing" => filter::zero_crossing(image)?.into(),
        "zero_crossing_edges" => filter::zero_crossing_based_edge_detection(
            image,
            &o.list("variance")?,
            o.get("max-error", 0.01)?,
        )?
        .into(),
        "canny" => {
            let default = filter::CannyOptions::default();
            let parameters = filter::CannyOptions {
                variance: o.get("variance", default.variance)?,
                maximum_error: o.get("max-error", default.maximum_error)?,
                lower_threshold: o.get("lower", default.lower_threshold)?,
                upper_threshold: o.get("upper", default.upper_threshold)?,
            };
            filter::canny_edge_detection(image, &parameters)?.into()
        }
        "noise" => filter::noise(image, o.get("radius", 1)?)?.into(),
        "contour" => filter::simple_contour_extractor(
            image,
            T::from_f64(o.get("foreground", 1.0)?),
            T::from_f64(o.get("background", 0.0)?),
            o.get("radius", 1)?,
        )?
        .into(),
        "bilateral" => {
            filter::bilateral(image, &o.list("domain-sigma")?, o.get("range-sigma", 50.0)?)?.into()
        }
        "gradient_anisotropic_diffusion" => {
            filter::gradient_anisotropic_diffusion(image, &diffusion(o)?)?.into()
        }
        "curvature_anisotropic_diffusion" => {
            filter::curvature_anisotropic_diffusion(image, &diffusion(o)?)?.into()
        }
        "curvature_flow" => filter::curvature_flow(
            image,
            o.get("iterations", 1)?,
            o.get("time-step", 0.05)?,
            spacing(true)?,
        )?
        .into(),
        "min_max_curvature_flow" => filter::min_max_curvature_flow(
            image,
            o.get("iterations", 1)?,
            o.get("time-step", 0.05)?,
            o.get("radius", 2)?,
        )?
        .into(),
        "binary_min_max_curvature_flow" => filter::binary_min_max_curvature_flow(
            image,
            o.get("iterations", 1)?,
            o.get("time-step", 0.05)?,
            o.get("radius", 2)?,
            o.get("threshold", 0.0)?,
        )?
        .into(),
        "objectness" => {
            let hessian = filter::hessian_recursive_gaussian(image, sigma()?, false)?;
            filter::hessian_to_objectness_measure(&hessian, &objectness(o)?)?.into()
        }
        "vesselness" => {
            let hessian = filter::hessian_recursive_gaussian(image, sigma()?, false)?;
            filter::hessian_3d_to_vesselness_measure(
                &hessian,
                o.get("alpha1", 0.5)?,
                o.get("alpha2", 2.0)?,
            )?
            .into()
        }
        "multi_scale" => {
            let default = filter::SigmaSteps::default();
            let sigmas = filter::SigmaSteps {
                minimum: o.get("minimum", default.minimum)?,
                maximum: o.get("maximum", default.maximum)?,
                steps: o.get("steps", default.steps)?,
                method: if o.flag("equispaced", false)? {
                    filter::SigmaStepMethod::Equispaced
                } else {
                    filter::SigmaStepMethod::Logarithmic
                },
            };
            let parameters = objectness(o)?;
            let result = filter::multi_scale_hessian_based_measure(
                image,
                &sigmas,
                o.flag("non-negative", true)?,
                |hessian| filter::hessian_to_objectness_measure(hessian, &parameters),
            )?;
            if o.flag("scales", false)? {
                result.scales.into()
            } else {
                result.measure.into()
            }
        }
        "difference_of_gaussians_gradient" => component(
            filter::difference_of_gaussians_gradient(image, o.get("width", 2)?)?,
            o,
        )?
        .into(),
        other => return Err(Error::invalid(format!("unknown operation {other}"))),
    };
    Ok(out)
}

fn execute(args: &[String]) -> Result<()> {
    let [operation, output, rest @ ..] = args else {
        return Err(Error::invalid(
            "usage: run_smooth OPERATION OUTPUT INPUT... [--key value]...",
        ));
    };
    let mut inputs = Vec::new();
    let mut options = Options(HashMap::new());
    let mut rest = rest.iter();
    while let Some(arg) = rest.next() {
        match arg.strip_prefix("--") {
            None => inputs.push(arg),
            Some(key) => {
                let value = rest
                    .next()
                    .ok_or_else(|| Error::invalid(format!("--{key} needs a value")))?;
                options.0.insert(key.to_string(), value.clone());
            }
        }
    }
    // Takes no image: prints the kernel.
    if operation == "gaussian_operator" {
        let kernel = filter::gaussian_operator(
            options.get("variance", 1.0)?,
            options.get("max-error", 0.01)?,
            options.get("max-width", 32)?,
        )?;
        for c in kernel {
            println!("{c:e}");
        }
        return Ok(());
    }
    let result = if operation.starts_with("vector_") {
        run_vector(operation, &inputs, &options)?
    } else {
        let [input] = inputs.as_slice() else {
            return Err(Error::invalid("this operation takes one input image"));
        };
        let image = itk::io::read(input)?;
        with_image!(&image, i => run(operation, i, &options))?
    };
    itk::io::write(output, &result)
}

/// The operations on vector images, one input file per component.
fn run_vector(operation: &str, inputs: &[&String], o: &Options) -> Result<AnyImage> {
    let images = inputs
        .iter()
        .map(|path| Ok(itk::io::read(path)?.cast::<f32>()))
        .collect::<Result<Vec<_>>>()?;
    Ok(match operation {
        "vector_gradient_magnitude" => filter::vector_gradient_magnitude(
            &images,
            o.flag("principal", true)?,
            o.flag("use-spacing", true)?,
        )?
        .into(),
        "vector_gradient_anisotropic_diffusion" => component(
            filter::vector_gradient_anisotropic_diffusion(&images, &diffusion(o)?)?,
            o,
        )?
        .into(),
        "vector_gradient_vector_flow" => component(
            filter::gradient_vector_flow(
                &images,
                o.get("iterations", 2)?,
                o.get("noise-level", 200.0)?,
            )?,
            o,
        )?
        .into(),
        other => return Err(Error::invalid(format!("unknown operation {other}"))),
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match execute(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
