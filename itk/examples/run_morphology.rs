//! Runs one morphology operation on files, for comparison with ITK
//! (`interop/morphology.py`).
//!
//! ```text
//! run_morphology OPERATION OUTPUT INPUT... [--key value]...
//! ```

use std::collections::HashMap;
use std::error::Error;
use std::process::ExitCode;
use std::str::FromStr;

use itk::segmentation::{
    ConfidenceConnected, Connectivity, FlatStructuringElement, IsolatedConnected,
};
use itk::{AnyImage, Image, Pixel, with_image};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The `--key value` arguments.
struct Options(HashMap<String, String>);

impl Options {
    fn get<T: FromStr>(&self, key: &str, default: T) -> Result<T> {
        match self.0.get(key) {
            None => Ok(default),
            Some(text) => text
                .parse()
                .map_err(|_| format!("bad --{key} {text:?}").into()),
        }
    }

    fn list<T: FromStr>(&self, key: &str) -> Result<Vec<T>> {
        let text = self.0.get(key).ok_or_else(|| format!("missing --{key}"))?;
        text.split(',')
            .map(|v| {
                v.parse()
                    .map_err(|_| format!("bad --{key} {text:?}").into())
            })
            .collect()
    }

    /// Seeds written `x,y;x,y`.
    fn seeds(&self, key: &str) -> Result<Vec<Vec<usize>>> {
        let text = self.0.get(key).ok_or_else(|| format!("missing --{key}"))?;
        text.split(';')
            .map(|seed| {
                seed.split(',')
                    .map(|v| {
                        v.parse()
                            .map_err(|_| format!("bad --{key} {text:?}").into())
                    })
                    .collect()
            })
            .collect()
    }

    fn flag(&self, key: &str, default: bool) -> Result<bool> {
        Ok(self.get(key, u8::from(default))? != 0)
    }

    fn connectivity(&self) -> Result<Connectivity> {
        Ok(if self.flag("full", false)? {
            Connectivity::Full
        } else {
            Connectivity::Face
        })
    }

    fn kernel(&self) -> Result<FlatStructuringElement> {
        let radius: Vec<usize> = self.list("radius")?;
        let shape: String = self.get("shape", "ball".to_string())?;
        Ok(match shape.as_str() {
            "ball" => FlatStructuringElement::ball(&radius)?,
            "ball_parametric" => FlatStructuringElement::ball_parametric(&radius)?,
            "box" => FlatStructuringElement::box_(&radius)?,
            "cross" => FlatStructuringElement::cross(&radius)?,
            other => return Err(format!("unknown shape {other:?}").into()),
        })
    }
}

/// The second input, converted to the pixel type of the first.
fn second<T: Pixel>(inputs: &[AnyImage], _like: &Image<T>) -> Result<Image<T>> {
    Ok(inputs.get(1).ok_or("a second input is needed")?.cast())
}

/// Runs an operation whose result has the type of its input.
fn same<T: Pixel>(
    operation: &str,
    image: &Image<T>,
    inputs: &[AnyImage],
    options: &Options,
) -> Result<Option<Image<T>>> {
    use itk::segmentation as s;
    let full = || options.connectivity();
    let foreground = || -> Result<T> { Ok(T::from_f64(options.get("fg", 1.0)?)) };
    let background = || -> Result<T> { Ok(T::from_f64(options.get("bg", 0.0)?)) };
    Ok(Some(match operation {
        "dilate" => s::grayscale_dilate(image, &options.kernel()?)?,
        "erode" => s::grayscale_erode(image, &options.kernel()?)?,
        "opening" => s::grayscale_morphological_opening(image, &options.kernel()?)?,
        "closing" => s::grayscale_morphological_closing(image, &options.kernel()?)?,
        "gradient" => s::morphological_gradient(image, &options.kernel()?)?,
        "white_top_hat" => s::white_top_hat(image, &options.kernel()?)?,
        "black_top_hat" => s::black_top_hat(image, &options.kernel()?)?,
        "reconstruction_dilation" => {
            s::reconstruction_by_dilation(image, &second(inputs, image)?, full()?)?
        }
        "reconstruction_erosion" => {
            s::reconstruction_by_erosion(image, &second(inputs, image)?, full()?)?
        }
        "geodesic_dilate" => s::grayscale_geodesic_dilate(image, &second(inputs, image)?, full()?)?,
        "geodesic_erode" => s::grayscale_geodesic_erode(image, &second(inputs, image)?, full()?)?,
        "fillhole" => s::grayscale_fillhole(image, full()?)?,
        "grind_peak" => s::grayscale_grind_peak(image, full()?)?,
        "h_maxima" => s::h_maxima(image, options.get("h", 0.0)?, full()?)?,
        "h_minima" => s::h_minima(image, options.get("h", 0.0)?, full()?)?,
        "h_convex" => s::h_convex(image, options.get("h", 0.0)?, full()?)?,
        "h_concave" => s::h_concave(image, options.get("h", 0.0)?, full()?)?,
        "opening_by_reconstruction" => s::opening_by_reconstruction(
            image,
            &options.kernel()?,
            full()?,
            options.flag("preserve", false)?,
        )?,
        "closing_by_reconstruction" => s::closing_by_reconstruction(
            image,
            &options.kernel()?,
            full()?,
            options.flag("preserve", false)?,
        )?,
        "connected_opening" => {
            s::grayscale_connected_opening(image, &options.list("seed")?, full()?)?
        }
        "connected_closing" => {
            s::grayscale_connected_closing(image, &options.list("seed")?, full()?)?
        }
        "valued_regional_maxima" => s::valued_regional_maxima(image, full()?)?,
        "valued_regional_minima" => s::valued_regional_minima(image, full()?)?,
        "binary_dilate" => s::binary_dilate(image, &options.kernel()?, foreground()?)?,
        "binary_erode" => s::binary_erode(image, &options.kernel()?, foreground()?, background()?)?,
        "binary_opening" => s::binary_morphological_opening(
            image,
            &options.kernel()?,
            foreground()?,
            background()?,
        )?,
        "binary_closing" => {
            s::binary_morphological_closing(image, &options.kernel()?, foreground()?)?
        }
        "binary_opening_by_reconstruction" => s::binary_opening_by_reconstruction(
            image,
            &options.kernel()?,
            full()?,
            foreground()?,
            background()?,
        )?,
        "binary_closing_by_reconstruction" => {
            s::binary_closing_by_reconstruction(image, &options.kernel()?, full()?, foreground()?)?
        }
        "pruning" => s::binary_pruning(image, options.get("iterations", 3)?)?,
        _ => return Ok(None),
    }))
}

/// Runs an operation whose result is a mask or a label image.
fn other<T: Pixel>(
    operation: &str,
    image: &Image<T>,
    inputs: &[AnyImage],
    options: &Options,
) -> Result<AnyImage>
where
    AnyImage: From<Image<T>>,
{
    use itk::segmentation as s;
    let full = options.connectivity()?;
    let mask = || -> AnyImage { AnyImage::from(image.clone()) };
    Ok(match operation {
        "double_threshold" => {
            let t: Vec<f64> = options.list("t")?;
            let t: [f64; 4] = t.try_into().map_err(|_| "--t needs four values")?;
            s::double_threshold(image, t, full)?.into()
        }
        "regional_maxima" => s::regional_maxima(image, full, options.flag("flat", true)?)?.into(),
        "regional_minima" => s::regional_minima(image, full, options.flag("flat", true)?)?.into(),
        "thinning" => s::binary_thinning(image)?.into(),
        "connected_component" => {
            let found = s::connected_component(&mask().cast(), full)?;
            println!("{}", found.count);
            found.labels.into()
        }
        "relabel" => {
            let found =
                s::relabel_component(image, options.get("min", 0)?, options.flag("sort", true)?)?;
            println!("{}", found.count);
            let sizes: Vec<String> = found.sizes.iter().map(ToString::to_string).collect();
            println!("{}", sizes.join(","));
            found.labels.into()
        }
        "scalar_connected_component" => {
            let mask = inputs.get(1).map(AnyImage::cast::<u8>);
            let found = s::scalar_connected_component(
                image,
                options.get("threshold", 0.0)?,
                mask.as_ref(),
                full,
            )?;
            println!("{}", found.count);
            found.labels.into()
        }
        "neighborhood_connected" => s::neighborhood_connected(
            image,
            &options.seeds("seeds")?,
            options.get("lower", f64::NEG_INFINITY)?,
            options.get("upper", f64::INFINITY)?,
            &options.list("radius")?,
        )?
        .into(),
        "confidence_connected" => {
            let found = s::confidence_connected(
                image,
                &options.seeds("seeds")?,
                ConfidenceConnected {
                    multiplier: options.get("multiplier", 2.5)?,
                    number_of_iterations: options.get("iterations", 4)?,
                    initial_neighborhood_radius: options.get("radius", 1)?,
                },
            )?;
            println!("{} {}", found.mean, found.variance);
            found.mask.into()
        }
        "isolated_connected" => {
            let defaults = IsolatedConnected::default();
            let found = s::isolated_connected(
                image,
                &options.seeds("seeds1")?,
                &options.seeds("seeds2")?,
                IsolatedConnected {
                    lower: options.get("lower", defaults.lower)?,
                    upper: options.get("upper", defaults.upper)?,
                    isolated_value_tolerance: options
                        .get("tolerance", defaults.isolated_value_tolerance)?,
                    find_upper_threshold: options.flag("find-upper", true)?,
                },
            )?;
            println!(
                "{} {}",
                found.isolated_value,
                u8::from(found.thresholding_failed)
            );
            found.mask.into()
        }
        "watershed" => s::morphological_watershed(
            image,
            options.get("level", 0.0)?,
            options.flag("line", true)?,
            full,
        )?
        .into(),
        "watershed_markers" => {
            let markers = inputs.get(1).ok_or("a marker image is needed")?.cast();
            s::morphological_watershed_from_markers(
                image,
                &markers,
                options.flag("line", true)?,
                full,
            )?
            .into()
        }
        _ => return Err(format!("unknown operation {operation:?}").into()),
    })
}

fn run() -> Result<()> {
    let mut words = std::env::args().skip(1);
    let operation = words.next().ok_or("missing operation")?;
    let output = words.next().ok_or("missing output")?;
    let mut inputs = Vec::new();
    let mut options = Options(HashMap::new());
    while let Some(word) = words.next() {
        if let Some(key) = word.strip_prefix("--") {
            let value = words.next().ok_or("an option without a value")?;
            options.0.insert(key.to_string(), value);
        } else {
            inputs.push(itk::io::read(word)?);
        }
    }
    let first = inputs.first().ok_or("missing input")?;
    let result: AnyImage = with_image!(first, image => {
        match same(&operation, image, &inputs, &options)? {
            Some(out) => out.into(),
            None => other(&operation, image, &inputs, &options)?,
        }
    });
    itk::io::write(output, &result)?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("run_morphology: {e}");
            ExitCode::FAILURE
        }
    }
}
