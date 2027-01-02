//! Runs one math filter, for comparison with ITK (`interop/pixelmath.py`).
//!
//! `run_pixelmath OPERATION OUTPUT INPUT... [--key value]...`
//!
//! `--out TYPE` sets the output pixel type of operations that allow it; it
//! defaults to the type of the first input. Colour operations write the channel
//! named by `--channel`. Scalar results are printed.

use std::collections::BTreeMap;
use std::process::ExitCode;
use std::str::FromStr;

use itk::filter::*;
use itk::{AnyImage, Error, Image, Pixel, PixelType, Result, with_image};

/// Runs `$body` with `$u` standing for the integer pixel type `$type`.
macro_rules! integers {
    ($type:expr, $u:ident => $body:expr) => {
        match $type {
            PixelType::U8 => {
                type $u = u8;
                $body
            }
            PixelType::I8 => {
                type $u = i8;
                $body
            }
            PixelType::U16 => {
                type $u = u16;
                $body
            }
            PixelType::I16 => {
                type $u = i16;
                $body
            }
            PixelType::U32 => {
                type $u = u32;
                $body
            }
            PixelType::I32 => {
                type $u = i32;
                $body
            }
            other => {
                return Err(Error::unsupported(format!(
                    "{other} is not an integer type"
                )))
            }
        }
    };
}

/// As `integers`, for floating point types.
macro_rules! reals {
    ($type:expr, $u:ident => $body:expr) => {
        match $type {
            PixelType::F32 => {
                type $u = f32;
                $body
            }
            PixelType::F64 => {
                type $u = f64;
                $body
            }
            other => {
                return Err(Error::unsupported(format!(
                    "{other} is not a floating point type"
                )));
            }
        }
    };
}

/// As `integers`, for every type.
macro_rules! any_type {
    ($type:expr, $u:ident => $body:expr) => {
        match $type {
            PixelType::F32 => {
                type $u = f32;
                $body
            }
            PixelType::F64 => {
                type $u = f64;
                $body
            }
            other => integers!(other, $u => $body),
        }
    };
}

struct Job {
    operation: String,
    output: String,
    inputs: Vec<AnyImage>,
    options: BTreeMap<String, String>,
}

impl Job {
    fn get<V: FromStr>(&self, key: &str, default: V) -> Result<V> {
        match self.options.get(key) {
            None => Ok(default),
            Some(text) => text
                .parse()
                .map_err(|_| Error::invalid(format!("bad --{key} {text:?}"))),
        }
    }

    fn list(&self, key: &str) -> Result<Vec<usize>> {
        let text = self
            .options
            .get(key)
            .ok_or_else(|| Error::invalid(format!("--{key} is needed")))?;
        text.split(',')
            .map(|v| {
                v.parse()
                    .map_err(|_| Error::invalid(format!("bad --{key} {text:?}")))
            })
            .collect()
    }

    fn input(&self, index: usize) -> Result<&AnyImage> {
        self.inputs
            .get(index)
            .ok_or_else(|| Error::invalid("too few inputs"))
    }

    /// An input that must already hold pixels of type `T`.
    fn typed<T: Pixel>(&self, index: usize) -> Result<Image<T>> {
        let image = self.input(index)?;
        if image.pixel_type() == T::TYPE {
            Ok(image.cast())
        } else {
            Err(Error::invalid(format!(
                "input {index} is {}, not {}",
                image.pixel_type(),
                T::TYPE
            )))
        }
    }

    fn all<T: Pixel>(&self) -> Result<Vec<Image<T>>> {
        (0..self.inputs.len()).map(|i| self.typed(i)).collect()
    }

    fn out_type(&self) -> Result<PixelType> {
        self.get("out", self.input(0)?.pixel_type())
    }

    fn write<T: Pixel>(&self, image: Image<T>) -> Result<()> {
        // The types are the same; this only names it to `AnyImage`.
        let any = any_type!(T::TYPE, V => AnyImage::from(image.cast::<V>()));
        itk::io::write(&self.output, &any)
    }

    fn write_channel(&self, channels: [Image<u8>; 3]) -> Result<()> {
        let wanted: usize = self.get("channel", 0)?;
        let image = channels
            .into_iter()
            .nth(wanted)
            .ok_or_else(|| Error::invalid("--channel is 0, 1, or 2"))?;
        self.write(image)
    }
}

/// The most negative and largest finite values of a pixel type.
fn limits<T: Pixel>() -> (f64, f64) {
    match T::TYPE {
        PixelType::F32 => (f64::from(f32::MIN), f64::from(f32::MAX)),
        PixelType::F64 => (f64::MIN, f64::MAX),
        // Integer conversion saturates.
        _ => (f64::NEG_INFINITY, f64::INFINITY),
    }
}

/// Operations that take one image and any output type.
fn unary<T: Pixel, U: Pixel>(job: &Job, image: &Image<T>) -> Result<Option<Image<U>>> {
    Ok(Some(match job.operation.as_str() {
        "abs" => abs(image),
        "square" => square(image),
        "sqrt" => sqrt(image),
        "exp" => exp(image),
        "log" => log(image),
        "log10" => log10(image),
        "sin" => sin(image),
        "cos" => cos(image),
        "tan" => tan(image),
        "asin" => asin(image),
        "acos" => acos(image),
        "atan" => atan(image),
        "bounded_reciprocal" => bounded_reciprocal(image),
        "round" => round(image),
        "exp_negative" => exp_negative(image, job.get("factor", 1.0)?),
        "sigmoid" => sigmoid(
            image,
            job.get("alpha", 1.0)?,
            job.get("beta", 0.0)?,
            U::from_f64(job.get("min", 0.0)?),
            U::from_f64(job.get("max", 1.0)?),
        ),
        _ => return Ok(None),
    }))
}

/// Operations that take two or more images of one type and any output type.
fn combine<T: Pixel, U: Pixel>(job: &Job, images: &[Image<T>]) -> Result<Option<Image<U>>> {
    let all: Vec<&Image<T>> = images.iter().collect();
    let pair = || match images {
        [a, b, ..] => Ok((a, b)),
        _ => Err(Error::invalid("two inputs are needed")),
    };
    let triple = || match images {
        [a, b, c, ..] => Ok((a, b, c)),
        _ => Err(Error::invalid("three inputs are needed")),
    };
    Ok(Some(match job.operation.as_str() {
        "atan2" => pair().and_then(|(a, b)| atan2(a, b))?,
        "binary_magnitude" => pair().and_then(|(a, b)| binary_magnitude(a, b))?,
        "pow" => pair().and_then(|(a, b)| pow(a, b))?,
        "squared_difference" => pair().and_then(|(a, b)| squared_difference(a, b))?,
        "weighted_add" => {
            let alpha = job.get("alpha", 0.5)?;
            pair().and_then(|(a, b)| weighted_add(a, b, alpha))?
        }
        "constrained_value_addition" => {
            pair().and_then(|(a, b)| constrained_value_addition(a, b))?
        }
        "constrained_value_difference" => {
            pair().and_then(|(a, b)| constrained_value_difference(a, b))?
        }
        "ternary_add" => triple().and_then(|(a, b, c)| ternary_add(a, b, c))?,
        "ternary_magnitude" => triple().and_then(|(a, b, c)| ternary_magnitude(a, b, c))?,
        "ternary_magnitude_squared" => {
            triple().and_then(|(a, b, c)| ternary_magnitude_squared(a, b, c))?
        }
        "nary_add" => nary_add(&all)?,
        "vector_magnitude" => vector_magnitude(&all)?,
        "edge_potential" => edge_potential(&all)?,
        "rgb_to_luminance" => triple().and_then(|(r, g, b)| rgb_to_luminance(r, g, b))?,
        _ => return Ok(None),
    }))
}

/// Operations whose output has the input's type, or a fixed one.
fn same_type<T: Pixel>(job: &Job, image: &Image<T>) -> Result<()> {
    let second = || job.typed::<T>(1);
    let value = |key: &str, default: f64| -> Result<T> { Ok(T::from_f64(job.get(key, default)?)) };
    let seed = || job.get("seed", 0u64);
    match job.operation.as_str() {
        "add" => job.write(add(image, &second()?)?),
        "subtract" => job.write(subtract(image, &second()?)?),
        "multiply" => job.write(multiply(image, &second()?)?),
        "absolute_difference" => job.write(absolute_difference(image, &second()?)?),
        "clamp" => job.write(clamp(
            image,
            value("low", f64::NEG_INFINITY)?,
            value("high", f64::INFINITY)?,
        )),
        "invert" => job.write(invert(image, value("maximum", f64::INFINITY)?)),
        "shift_scale" => job.write(shift_scale(
            image,
            job.get("shift", 0.0)?,
            job.get("scale", 1.0)?,
        )),
        "normalize" => job.write(normalize(image)),
        "mask" => {
            let outside = value("outside", 0.0)?;
            with_image!(job.input(1)?, m => job.write(mask(image, m, outside)?))
        }
        "not" => job.write(not(image)),
        "divide" => job.write(divide(image, &second()?)?),
        "maximum" => job.write(maximum(image, &second()?)?),
        "minimum" => job.write(minimum(image, &second()?)?),
        "nary_maximum" => {
            let images = job.all::<T>()?;
            job.write(nary_maximum(&images.iter().collect::<Vec<_>>())?)
        }
        "modulus" => integers!(T::TYPE, V => {
            job.write(modulus::<V>(&job.typed(0)?, &job.typed(1)?)?)
        }),
        "and" => integers!(T::TYPE, V => job.write(and::<V>(&job.typed(0)?, &job.typed(1)?)?)),
        "or" => integers!(T::TYPE, V => job.write(or::<V>(&job.typed(0)?, &job.typed(1)?)?)),
        "xor" => integers!(T::TYPE, V => job.write(xor::<V>(&job.typed(0)?, &job.typed(1)?)?)),
        "mask_negated" | "mask_with_value" => {
            let mask = job.input(1)?;
            let outside = value("outside", 0.0)?;
            with_image!(mask, m => {
                let masking = Pixel::from_f64(job.get("masking-value", 0.0)?);
                if job.operation == "mask_negated" {
                    job.write(mask_negated(image, m, masking, outside)?)
                } else {
                    job.write(mask_with_value(image, m, masking, outside)?)
                }
            })
        }
        "checker_board" => job.write(checker_board(image, &second()?, &job.list("pattern")?)?),
        "similarity_index" => {
            println!("{}", similarity_index(image, &second()?)?);
            Ok(())
        }
        "additive_gaussian_noise" => job.write(additive_gaussian_noise(
            image,
            job.get("mean", 0.0)?,
            job.get("standard-deviation", 1.0)?,
            seed()?,
        )?),
        "salt_and_pepper_noise" => job.write(salt_and_pepper_noise(
            image,
            job.get("probability", 0.01)?,
            value("salt", limits::<T>().1)?,
            value("pepper", limits::<T>().0)?,
            seed()?,
        )?),
        "shot_noise" => job.write(shot_noise(image, job.get("scale", 1.0)?, seed()?)?),
        "speckle_noise" => job.write(speckle_noise(
            image,
            job.get("standard-deviation", 1.0)?,
            seed()?,
        )?),
        "colormap" => {
            let name: String = job.get("colormap", "Grey".to_string())?;
            let colormap = Colormap::ALL
                .into_iter()
                .find(|c| format!("{c:?}").eq_ignore_ascii_case(&name))
                .ok_or_else(|| Error::invalid(format!("unknown colormap {name:?}")))?;
            let range = match (job.options.get("low"), job.options.get("high")) {
                (None, None) => None,
                _ => Some((job.get("low", 0.0)?, job.get("high", 0.0)?)),
            };
            job.write_channel(scalar_to_rgb_colormap(image, colormap, range)?)
        }
        "label_to_rgb" => integers!(T::TYPE, V => {
            let background = V::from_f64(job.get("background-value", 0.0)?);
            job.write_channel(label_to_rgb::<V>(&job.typed(0)?, background, [0; 3])?)
        }),
        other => Err(Error::invalid(format!("unknown operation {other:?}"))),
    }
}

fn run(job: &Job) -> Result<()> {
    let first = job.input(0)?;
    match job.operation.as_str() {
        "rescale_intensity" | "intensity_window" => {
            let out = job.out_type()?;
            with_image!(first, a => any_type!(out, U => {
                let minimum = U::from_f64(job.get("min", 0.0)?);
                let maximum = U::from_f64(job.get("max", 255.0)?);
                if job.operation == "rescale_intensity" {
                    job.write(rescale_intensity(a, minimum, maximum))
                } else {
                    let center = job.get("center", 0.0)?;
                    let width = job.get("width", 1.0)?;
                    job.write(intensity_window(a, center, width, minimum, maximum)?)
                }
            }))
        }
        "normalize_to_constant" => {
            let constant = job.get("constant", 1.0)?;
            reals!(job.out_type()?, U => with_image!(first, a => {
                job.write(normalize_to_constant::<_, U>(a, constant)?)
            }))
        }
        "histogram_matching" => reals!(first.pixel_type(), T => {
            job.write(histogram_matching::<T>(
                &job.typed(0)?,
                &job.typed(1)?,
                job.get("levels", 256)?,
                job.get("match-points", 1)?,
                job.get("threshold-at-mean", true)?,
            )?)
        }),
        "staple" => reals!(job.out_type()?, U => with_image!(first, a => {
            let mut images = vec![a.clone()];
            for i in 1..job.inputs.len() {
                images.push(job.typed(i)?);
            }
            let result = staple::<_, U>(
                &images.iter().collect::<Vec<_>>(),
                Pixel::from_f64(job.get("foreground", 1.0)?),
                job.get("maximum-iterations", usize::MAX)?,
                job.get("confidence-weight", 1.0)?,
            )?;
            println!("{}", result.iterations);
            for values in [&result.sensitivity, &result.specificity] {
                let text: Vec<String> = values.iter().map(ToString::to_string).collect();
                println!("{}", text.join(" "));
            }
            job.write(result.probability)
        })),
        "label_overlay" => {
            let image: Image<u8> = job.typed(0)?;
            let opacity = job.get("opacity", 0.5)?;
            integers!(job.input(1)?.pixel_type(), L => {
                let background = L::from_f64(job.get("background-value", 0.0)?);
                job.write_channel(label_overlay::<L>(&image, &job.typed(1)?, opacity, background)?)
            })
        }
        _ => {
            let out = job.out_type()?;
            with_image!(first, a => {
                let done = any_type!(out, U => {
                    let one = unary::<_, U>(job, a)?;
                    let result = match one {
                        Some(image) => Some(image),
                        None => {
                            let mut images = vec![a.clone()];
                            if job.inputs.len() > 1 {
                                for i in 1..job.inputs.len() {
                                    // Only the combining operations need this.
                                    match job.typed(i) {
                                        Ok(image) => images.push(image),
                                        Err(_) => break,
                                    }
                                }
                            }
                            combine::<_, U>(job, &images)?
                        }
                    };
                    match result {
                        Some(image) => {
                            job.write(image)?;
                            true
                        }
                        None => false,
                    }
                });
                if done { Ok(()) } else { same_type(job, a) }
            })
        }
    }
}

fn parse() -> Result<Job> {
    let mut args = std::env::args().skip(1);
    let usage =
        || Error::invalid("usage: run_pixelmath OPERATION OUTPUT INPUT... [--key value]...");
    let operation = args.next().ok_or_else(usage)?;
    let output = args.next().ok_or_else(usage)?;
    let (mut inputs, mut options) = (Vec::new(), BTreeMap::new());
    while let Some(arg) = args.next() {
        match arg.strip_prefix("--") {
            Some(key) => {
                options.insert(key.to_string(), args.next().ok_or_else(usage)?);
            }
            None => inputs.push(itk::io::read(&arg)?),
        }
    }
    Ok(Job {
        operation,
        output,
        inputs,
        options,
    })
}

fn main() -> ExitCode {
    match parse().and_then(|job| run(&job)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
