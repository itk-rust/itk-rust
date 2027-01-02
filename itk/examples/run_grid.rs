//! Runs one `grid` filter, for `interop/grid.py` to compare with ITK.
//!
//! `run_grid OPERATION OUTPUT INPUT... [--key value]...`

use std::collections::HashMap;
use std::process::ExitCode;
use std::str::FromStr;

use itk::filter::*;
use itk::interpolate::Interpolation;
use itk::{AnyImage, Error, Image, Pixel, Result, with_image};

struct Args {
    operation: String,
    output: String,
    inputs: Vec<String>,
    options: HashMap<String, String>,
}

impl Args {
    fn parse(mut words: impl Iterator<Item = String>) -> Result<Self> {
        let usage = || Error::invalid("usage: run_grid OPERATION OUTPUT INPUT... [--key value]...");
        let operation = words.next().ok_or_else(usage)?;
        let output = words.next().ok_or_else(usage)?;
        let mut inputs = Vec::new();
        let mut options = HashMap::new();
        while let Some(word) = words.next() {
            if let Some(key) = word.strip_prefix("--") {
                options.insert(key.to_owned(), words.next().ok_or_else(usage)?);
            } else {
                inputs.push(word);
            }
        }
        Ok(Self {
            operation,
            output,
            inputs,
            options,
        })
    }

    fn text(&self, key: &str) -> Result<&str> {
        self.options
            .get(key)
            .map(String::as_str)
            .ok_or_else(|| Error::invalid(format!("--{key} is required")))
    }

    fn list<T: FromStr>(&self, key: &str) -> Result<Vec<T>> {
        self.text(key)?
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse()
                    .map_err(|_| Error::invalid(format!("--{key}: cannot read {s:?}")))
            })
            .collect()
    }

    fn one<T: FromStr>(&self, key: &str) -> Result<T> {
        self.list(key)?
            .into_iter()
            .next()
            .ok_or_else(|| Error::invalid(format!("--{key} is empty")))
    }

    fn or<T: FromStr>(&self, key: &str, default: T) -> Result<T> {
        if self.options.contains_key(key) {
            self.one(key)
        } else {
            Ok(default)
        }
    }

    fn flag(&self, key: &str) -> Result<bool> {
        Ok(self.or::<u8>(key, 0)? != 0)
    }

    fn flags(&self, key: &str) -> Result<Vec<bool>> {
        Ok(self.list::<u8>(key)?.into_iter().map(|v| v != 0).collect())
    }

    fn value<T: Pixel>(&self, key: &str, default: f64) -> Result<T> {
        Ok(T::from_f64(self.or(key, default)?))
    }

    fn interpolation(&self) -> Result<Interpolation> {
        Ok(if self.flag("nearest")? {
            Interpolation::Nearest
        } else {
            Interpolation::Linear
        })
    }
}

/// The input as its own pixel type; every input must share it.
fn typed<T: Pixel>(images: &[AnyImage]) -> Result<Vec<Image<T>>> {
    images
        .iter()
        .map(|i| {
            if i.pixel_type() == T::TYPE {
                Ok(i.cast())
            } else {
                Err(Error::invalid("the inputs differ in pixel type"))
            }
        })
        .collect()
}

fn component<T: Pixel>(mut images: impl AsMut<[Image<T>]>, args: &Args) -> Result<Image<T>> {
    let k: usize = args.or("component", 0)?;
    images
        .as_mut()
        .get(k)
        .cloned()
        .ok_or_else(|| Error::invalid("no such component"))
}

fn run<T: Pixel>(args: &Args, any: &[AnyImage], image: &Image<T>) -> Result<AnyImage>
where
    AnyImage: From<Image<T>>,
{
    let g = image.geometry();
    let out: Image<T> = match args.operation.as_str() {
        "flip" => flip_image(image, &args.flags("axes")?, args.flag("about-origin")?)?,
        "permute" => permute_axes(image, &args.list("order")?)?,
        "cyclic_shift" => cyclic_shift(image, &args.list("shift")?)?,
        "crop" => crop(image, &args.list("lower")?, &args.list("upper")?)?,
        "region_of_interest" => {
            region_of_interest(image, &args.list("start")?, &args.list("size")?)?
        }
        "shrink" => shrink(image, &args.list("factors")?)?,
        "bin_shrink" => bin_shrink(image, &args.list("factors")?)?,
        "expand" => expand(image, &args.list("factors")?, args.interpolation()?)?,
        "change_information" => {
            let list = |key: &str| -> Result<Option<Vec<f64>>> {
                args.options
                    .contains_key(key)
                    .then(|| args.list(key))
                    .transpose()
            };
            let (spacing, origin, direction) =
                (list("spacing")?, list("origin")?, list("direction")?);
            change_information(
                image,
                &ChangeInformation {
                    spacing: spacing.as_deref(),
                    origin: origin.as_deref(),
                    direction: direction.as_deref(),
                    center_image: args.flag("center")?,
                },
            )?
        }
        "orient" => orient_image(image, args.text("orientation")?)?,
        "constant_pad" => pad(
            image,
            &args.list("lower")?,
            &args.list("upper")?,
            args.value("value", 0.0)?,
        )?,
        "mirror_pad" => mirror_pad(
            image,
            &args.list("lower")?,
            &args.list("upper")?,
            args.or("decay", 1.0)?,
        )?,
        "wrap_pad" => wrap_pad(image, &args.list("lower")?, &args.list("upper")?)?,
        "zero_flux_neumann_pad" => {
            zero_flux_neumann_pad(image, &args.list("lower")?, &args.list("upper")?)?
        }
        "tile" => {
            let images = typed::<T>(any)?;
            tile(
                &images.iter().collect::<Vec<_>>(),
                &args.list("layout")?,
                args.value("default", 0.0)?,
            )?
        }
        "join_series" => {
            let images = typed::<T>(any)?;
            join_series(
                &images.iter().collect::<Vec<_>>(),
                args.or("spacing", 1.0)?,
                args.or("origin", 0.0)?,
            )?
        }
        "interleave" => {
            let images = typed::<T>(any)?;
            interleave(&images.iter().collect::<Vec<_>>())?
        }
        "interpolate" => {
            let images = typed::<T>(any)?;
            let second = images
                .get(1)
                .ok_or_else(|| Error::invalid("two images are needed"))?;
            interpolate_images(image, second, args.one("distance")?)?
        }
        "paste" => {
            let images = typed::<T>(any)?;
            let source = images
                .get(1)
                .ok_or_else(|| Error::invalid("a source image is needed"))?;
            let skip = if args.options.contains_key("skip") {
                args.flags("skip")?
            } else {
                Vec::new()
            };
            paste(
                image,
                source,
                &args.list("start")?,
                &args.list("size")?,
                &args.list("index")?,
                &skip,
            )?
        }
        "paste_constant" => paste_constant(
            image,
            args.value("value", 0.0)?,
            &args.list("size")?,
            &args.list("index")?,
        )?,
        "slice_by_slice" => {
            let radius: usize = args.one("radius")?;
            slice_by_slice(image, args.one("axis")?, |slice| median(slice, radius))?
        }
        "warp" => {
            let field: Vec<Image<f64>> = any.iter().skip(1).map(AnyImage::cast).collect();
            warp(
                image,
                &field,
                args.interpolation()?,
                args.value("padding", 0.0)?,
            )?
        }
        "gaussian_source" => gaussian_image_source(
            g,
            &args.list("sigma")?,
            &args.list("mean")?,
            args.or("scale", 255.0)?,
            args.flag("normalized")?,
        )?,
        "gabor_source" => gabor_image_source(
            g,
            &args.list("sigma")?,
            &args.list("mean")?,
            args.one("frequency")?,
            args.flag("imaginary")?,
        )?,
        "grid_source" => grid_image_source(
            g,
            &GridSource {
                sigma: &args.list::<f64>("sigma")?,
                grid_spacing: &args.list::<f64>("grid-spacing")?,
                grid_offset: &args.list::<f64>("grid-offset")?,
                scale: args.or("scale", 255.0)?,
                which_dimensions: &args.flags("which")?,
            },
        )?,
        "physical_point_source" => component(physical_point_image_source(g)?, args)?,
        "binary_contour" => binary_contour(
            image,
            args.value("foreground", 255.0)?,
            args.value("background", 0.0)?,
            args.flag("full")?,
        )?,
        "label_contour" => {
            label_contour(image, args.value("background", 0.0)?, args.flag("full")?)?
        }
        "change_label" => {
            let pairs: Vec<f64> = args.list("changes")?;
            let pairs: Vec<(T, T)> = pairs
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| (T::from_f64(p[0]), T::from_f64(p[1])))
                .collect();
            change_label(image, &pairs)?
        }
        // Prints one contour per line, as x,y pairs; the image passes through.
        "contours" => {
            let contours = contour_extractor_2d(
                image,
                args.one("value")?,
                args.flag("reverse")?,
                args.flag("connect-high")?,
            )?;
            for contour in contours {
                let words: Vec<String> = contour
                    .iter()
                    .map(|[x, y]| format!("{x:?},{y:?}"))
                    .collect();
                println!("{}", words.join(" "));
            }
            image.clone()
        }
        "label_to_rgb" => {
            let rgb = label_to_rgb(image, args.value("background", 0.0)?, [0; 3])?;
            return Ok(component(rgb, args)?.into());
        }
        "label_overlay" => {
            let grey = image_u8(any)?;
            let labels: Image<T> = typed::<T>(&any[1..])?.remove(0);
            let rgb = label_overlay(
                &grey,
                &labels,
                args.or("opacity", 0.5)?,
                args.value("background", 0.0)?,
            )?;
            return Ok(component(rgb, args)?.into());
        }
        other => return Err(Error::invalid(format!("unknown operation {other:?}"))),
    };
    Ok(out.into())
}

fn image_u8(any: &[AnyImage]) -> Result<Image<u8>> {
    match any.first() {
        Some(AnyImage::U8(image)) => Ok(image.clone()),
        _ => Err(Error::invalid("the grey image must be u8")),
    }
}

fn execute() -> Result<()> {
    let args = Args::parse(std::env::args().skip(1))?;
    let any = args
        .inputs
        .iter()
        .map(itk::io::read)
        .collect::<Result<Vec<_>>>()?;
    // The label overlay takes its pixel type from the labels, its second input.
    let lead = usize::from(args.operation == "label_overlay");
    let first = any
        .get(lead)
        .ok_or_else(|| Error::invalid("an input image is needed"))?;
    let out = with_image!(first, image => run(&args, &any, image))?;
    itk::io::write(&args.output, &out)
}

fn main() -> ExitCode {
    match execute() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
