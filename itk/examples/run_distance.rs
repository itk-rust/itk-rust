//! Runs one distance, label map, fast marching, Fourier, convolution, or
//! deconvolution operation, for comparison with ITK (`interop/distance.py`).
//!
//! `run_distance OPERATION OUTPUT INPUT... [--key value]...`

use std::collections::HashMap;
use std::error::Error;
use std::str::FromStr;

use itk::segmentation as seg;
use itk::{AnyImage, Image, Pixel, with_image};

type Outcome<T> = Result<T, Box<dyn Error>>;

struct Arguments {
    operation: String,
    output: String,
    inputs: Vec<String>,
    options: HashMap<String, String>,
}

impl Arguments {
    fn read() -> Outcome<Self> {
        let mut words = std::env::args().skip(1);
        let operation = words.next().ok_or("no operation")?;
        let output = words.next().ok_or("no output")?;
        let mut inputs = Vec::new();
        let mut options = HashMap::new();
        while let Some(word) = words.next() {
            match word.strip_prefix("--") {
                Some(key) => {
                    let value = words
                        .next()
                        .ok_or_else(|| format!("--{key} has no value"))?;
                    options.insert(key.to_owned(), value);
                }
                None => inputs.push(word),
            }
        }
        Ok(Self {
            operation,
            output,
            inputs,
            options,
        })
    }

    fn input(&self, k: usize) -> Outcome<AnyImage> {
        let path = self.inputs.get(k).ok_or("too few inputs")?;
        Ok(itk::io::read(path)?)
    }

    fn get<T: FromStr>(&self, key: &str, default: T) -> Outcome<T>
    where
        T::Err: Error + 'static,
    {
        match self.options.get(key) {
            Some(v) => Ok(v.parse()?),
            None => Ok(default),
        }
    }

    fn flag(&self, key: &str, default: bool) -> Outcome<bool> {
        Ok(self.get(key, u8::from(default))? != 0)
    }

    fn list<T: FromStr>(&self, key: &str) -> Outcome<Vec<T>>
    where
        T::Err: Error + 'static,
    {
        match self.options.get(key) {
            Some(v) => v.split(',').map(|s| Ok(s.parse()?)).collect(),
            None => Ok(Vec::new()),
        }
    }

    fn write<T: Pixel>(&self, image: Image<T>) -> Outcome<()>
    where
        AnyImage: From<Image<T>>,
    {
        itk::io::write(&self.output, &image.into())?;
        Ok(())
    }

    fn write_any(&self, image: AnyImage) -> Outcome<()> {
        itk::io::write(&self.output, &image)?;
        Ok(())
    }
}

fn row(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| format!("{v:?}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn indices(values: &[usize]) -> Vec<f64> {
    values.iter().map(|&v| v as f64).collect()
}

fn print_shape(label: i64, s: &seg::ShapeStatistics) {
    let line = |key: &str, values: &[f64]| println!("{label} {key} {}", row(values));
    line("NumberOfPixels", &[s.number_of_pixels as f64]);
    line("PhysicalSize", &[s.physical_size]);
    line("Centroid", &s.centroid);
    let mut bounds = indices(&s.bounding_box_index);
    bounds.extend(indices(&s.bounding_box_size));
    line("BoundingBox", &bounds);
    line(
        "NumberOfPixelsOnBorder",
        &[s.number_of_pixels_on_border as f64],
    );
    line("PerimeterOnBorder", &[s.perimeter_on_border]);
    line("PrincipalMoments", &s.principal_moments);
    line("PrincipalAxes", &s.principal_axes);
    line("Elongation", &[s.elongation]);
    line("Flatness", &[s.flatness]);
    line(
        "EquivalentSphericalRadius",
        &[s.equivalent_spherical_radius],
    );
    line(
        "EquivalentSphericalPerimeter",
        &[s.equivalent_spherical_perimeter],
    );
    line(
        "EquivalentEllipsoidDiameter",
        &s.equivalent_ellipsoid_diameter,
    );
    for (key, value) in [
        ("Perimeter", s.perimeter),
        ("Roundness", s.roundness),
        ("PerimeterOnBorderRatio", s.perimeter_on_border_ratio),
        ("FeretDiameter", s.feret_diameter),
    ] {
        if let Some(v) = value {
            line(key, &[v]);
        }
    }
}

fn print_intensity(label: i64, s: &seg::IntensityStatistics) {
    let line = |key: &str, values: &[f64]| println!("{label} {key} {}", row(values));
    line("Minimum", &[s.minimum]);
    line("Maximum", &[s.maximum]);
    line("Sum", &[s.sum]);
    line("Mean", &[s.mean]);
    line("Variance", &[s.variance]);
    line("StandardDeviation", &[s.standard_deviation]);
    line("Skewness", &[s.skewness]);
    line("Kurtosis", &[s.kurtosis]);
    line("Median", &[s.median]);
    line("MinimumIndex", &indices(&s.minimum_index));
    line("MaximumIndex", &indices(&s.maximum_index));
    line("CenterOfGravity", &s.center_of_gravity);
    line("WeightedPrincipalMoments", &s.weighted_principal_moments);
    line("WeightedPrincipalAxes", &s.weighted_principal_axes);
    line("WeightedElongation", &[s.weighted_elongation]);
    line("WeightedFlatness", &[s.weighted_flatness]);
}

fn map_options(a: &Arguments) -> Outcome<seg::DistanceMapOptions> {
    Ok(seg::DistanceMapOptions {
        inside_is_positive: a.flag("inside-is-positive", false)?,
        squared_distance: a.flag("squared-distance", false)?,
        use_image_spacing: a.flag("use-image-spacing", true)?,
        background_value: a.get("background-value", 0.0)?,
    })
}

fn binary_options<T: Pixel>(a: &Arguments) -> Outcome<seg::BinaryOptions<T>> {
    Ok(seg::BinaryOptions {
        foreground: T::from_f64(a.get("foreground", 255.0)?),
        background: T::from_f64(a.get("background", 0.0)?),
        connectivity: if a.flag("fully-connected", false)? {
            seg::Connectivity::Full
        } else {
            seg::Connectivity::Face
        },
    })
}

fn distance_operation(a: &Arguments) -> Outcome<bool> {
    let spacing = a.flag("use-image-spacing", true)?;
    match a.operation.as_str() {
        "maurer" => with_image!(a.input(0)?, i => {
            a.write(seg::signed_maurer_distance_map(&i, map_options(a)?)?)?;
        }),
        "danielsson" => with_image!(a.input(0)?, i => {
            let map = seg::danielsson_distance_map(&i, map_options(a)?)?;
            match a.get("output", "distance".to_owned())?.as_str() {
                "voronoi" => a.write_any(map.voronoi.into())?,
                "offset" => {
                    let axis: usize = a.get("axis", 0)?;
                    let offset = map.offsets.into_iter().nth(axis).ok_or("no such axis")?;
                    a.write(offset)?;
                }
                _ => a.write(map.distance)?,
            }
        }),
        "signed-danielsson" => with_image!(a.input(0)?, i => {
            a.write(seg::signed_danielsson_distance_map(&i, map_options(a)?)?)?;
        }),
        "chamfer" => with_image!(a.input(0)?, i => {
            a.write(seg::fast_chamfer_distance(&i, a.get("maximum-distance", 10.0)?)?)?;
        }),
        "iso-contour" => with_image!(a.input(0)?, i => {
            let far = a.get("far-value", 10.0)?;
            a.write(seg::iso_contour_distance(&i, a.get("level", 0.0)?, far)?)?;
        }),
        "approximate-signed" => with_image!(a.input(0)?, i => {
            let inside = a.get("inside-value", 1.0)?;
            let outside = a.get("outside-value", 0.0)?;
            a.write(seg::approximate_signed_distance_map(&i, inside, outside)?)?;
        }),
        "hausdorff" | "directed-hausdorff" => with_image!(a.input(0)?, i => {
            let other = a.input(1)?.cast::<f64>();
            let h = if a.operation == "hausdorff" {
                seg::hausdorff_distance(&i, &other, spacing)?
            } else {
                seg::directed_hausdorff_distance(&i, &other, spacing)?
            };
            println!("{:?} {:?}", h.distance, h.average);
        }),
        "contour-mean" | "contour-directed-mean" => with_image!(a.input(0)?, i => {
            let other = a.input(1)?.cast::<f64>();
            let d = if a.operation == "contour-mean" {
                seg::contour_mean_distance(&i, &other, spacing)?
            } else {
                seg::contour_directed_mean_distance(&i, &other, spacing)?
            };
            println!("{d:?}");
        }),
        _ => return Ok(false),
    }
    Ok(true)
}

fn label_operation(a: &Arguments) -> Outcome<bool> {
    let options = seg::LabelStatisticsOptions {
        compute_feret_diameter: a.flag("feret", false)?,
        bins: match a.get("bins", 0usize)? {
            0 => None,
            n => Some(n),
        },
    };
    let reverse = a.flag("reverse", false)?;
    let lambda = a.get("lambda", 0.0)?;
    let number = a.get("number", 1usize)?;
    let shape = || a.get("attribute", "NumberOfPixels".to_owned());
    let statistic = || a.get("attribute", "Mean".to_owned());
    match a.operation.as_str() {
        "shape-statistics" => with_image!(a.input(0)?, i => {
            for (label, s) in seg::label_shape_statistics(&i, options)? {
                print_shape(label, &s);
            }
        }),
        "intensity-statistics" => with_image!(a.input(0)?, i => {
            with_image!(a.input(1)?, f => {
                for (label, s) in seg::label_intensity_statistics(&i, &f, options)? {
                    print_shape(label, &s.shape);
                    print_intensity(label, &s.intensity);
                }
            })
        }),
        "shape-opening" => with_image!(a.input(0)?, i => {
            a.write(seg::label_shape_opening(&i, shape()?.parse()?, lambda, reverse)?)?;
        }),
        "shape-keep" => with_image!(a.input(0)?, i => {
            let attribute = shape()?.parse()?;
            a.write(seg::label_shape_keep_n_objects(&i, number, attribute, reverse)?)?;
        }),
        "shape-relabel" => with_image!(a.input(0)?, i => {
            a.write(seg::shape_relabel(&i, shape()?.parse()?, reverse)?)?;
        }),
        "statistics-opening" | "statistics-keep" | "statistics-relabel" => {
            with_image!(a.input(0)?, i => {
                with_image!(a.input(1)?, f => {
                    let attribute = statistic()?.parse()?;
                    let out = match a.operation.as_str() {
                        "statistics-opening" => {
                            seg::label_statistics_opening(&i, &f, attribute, lambda, reverse)?
                        }
                        "statistics-keep" => seg::label_statistics_keep_n_objects(
                            &i, &f, number, attribute, reverse,
                        )?,
                        _ => seg::statistics_relabel(&i, &f, attribute, reverse)?,
                    };
                    a.write(out)?;
                })
            })
        }
        "binary-shape-opening" => with_image!(a.input(0)?, i => {
            let attribute = shape()?.parse()?;
            let o = binary_options(a)?;
            a.write(seg::binary_shape_opening(&i, o, attribute, lambda, reverse)?)?;
        }),
        "binary-shape-keep" => with_image!(a.input(0)?, i => {
            let attribute = shape()?.parse()?;
            let o = binary_options(a)?;
            a.write(seg::binary_shape_keep_n_objects(&i, o, number, attribute, reverse)?)?;
        }),
        "binary-statistics-opening" | "binary-statistics-keep" => {
            with_image!(a.input(0)?, i => {
                with_image!(a.input(1)?, f => {
                    let attribute = statistic()?.parse()?;
                    let o = binary_options(a)?;
                    let out = if a.operation == "binary-statistics-keep" {
                        seg::binary_statistics_keep_n_objects(
                            &i, &f, o, number, attribute, reverse,
                        )?
                    } else {
                        seg::binary_statistics_opening(&i, &f, o, attribute, lambda, reverse)?
                    };
                    a.write(out)?;
                })
            })
        }
        "change-labels" => with_image!(a.input(0)?, i => {
            let list: Vec<f64> = a.list("changes")?;
            let changes: Vec<_> = list
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| (Pixel::from_f64(c[0]), Pixel::from_f64(c[1])))
                .collect();
            a.write(seg::change_labels(&i, &changes)?)?;
        }),
        "relabel-labels" => with_image!(a.input(0)?, i => {
            a.write(seg::relabel_labels(&i)?)?;
        }),
        "aggregate-labels" => with_image!(a.input(0)?, i => {
            a.write(seg::aggregate_labels(&i)?)?;
        }),
        "label-mask" => with_image!(a.input(0)?, i => {
            with_image!(a.input(1)?, f => {
                let label = Pixel::from_f64(a.get("label", 1.0)?);
                let background = Pixel::from_f64(a.get("background", 0.0)?);
                let negated = a.flag("negated", false)?;
                a.write(seg::label_map_mask(&i, &f, label, background, negated)?)?;
            })
        }),
        "auto-crop" => with_image!(a.input(0)?, i => {
            a.write(seg::auto_crop_labels(&i, &a.list("border")?)?)?;
        }),
        "binary-not" => with_image!(a.input(0)?, i => {
            let o = binary_options(a)?;
            a.write(seg::binary_not(&i, o.foreground, o.background))?;
        }),
        "grind-peak" => with_image!(a.input(0)?, i => {
            a.write(seg::binary_grind_peak(&i, binary_options(a)?))?;
        }),
        "reconstruction-dilation" | "reconstruction-erosion" => with_image!(a.input(1)?, mask => {
            let marker = a.input(0)?.cast();
            let o = binary_options(a)?;
            let out = if a.operation == "reconstruction-dilation" {
                seg::binary_reconstruction_by_dilation(&marker, &mask, o)?
            } else {
                seg::binary_reconstruction_by_erosion(&marker, &mask, o)?
            };
            a.write(out)?;
        }),
        _ => return Ok(false),
    }
    Ok(true)
}

/// Seeds from `--key x,y,value,x,y,value`, one group of `ndim + 1` each.
fn seeds(a: &Arguments, key: &str, ndim: usize) -> Outcome<Vec<seg::Seed>> {
    Ok(a.list::<f64>(key)?
        .chunks_exact(ndim + 1)
        .map(|c| seg::Seed {
            index: c[..ndim].iter().map(|&v| v as usize).collect(),
            value: c[ndim],
        })
        .collect())
}

fn march_operation(a: &Arguments) -> Outcome<bool> {
    if !a.operation.starts_with("march") {
        return Ok(false);
    }
    let mut options = seg::FastMarchingOptions::default();
    options.stopping_value = a.get("stopping-value", options.stopping_value)?;
    options.normalization_factor = a.get("normalization-factor", 1.0)?;
    with_image!(a.input(0)?, i => {
        let ndim = i.geometry().ndim();
        let trial = seeds(a, "trial", ndim)?;
        let alive = seeds(a, "alive", ndim)?;
        match a.operation.as_str() {
            "march" => a.write(seg::fast_marching(&i, &trial, &alive, options)?)?,
            "march-gradient" => {
                let (_, gradient) =
                    seg::fast_marching_upwind_gradient(&i, &trial, &alive, options)?;
                let axis: usize = a.get("axis", 0)?;
                a.write(gradient.into_iter().nth(axis).ok_or("no such axis")?)?;
            }
            _ => {
                let (_, values) = seg::fast_marching_extension(
                    &i,
                    &trial,
                    &a.list::<f64>("trial-values")?,
                    &alive,
                    &a.list::<f64>("alive-values")?,
                    options,
                )?;
                a.write(values)?;
            }
        }
    });
    Ok(true)
}

fn boundary(a: &Arguments) -> Outcome<seg::Boundary> {
    Ok(match a.get("boundary", "neumann".to_owned())?.as_str() {
        "zero" => seg::Boundary::Constant(0.0),
        "periodic" => seg::Boundary::Periodic,
        _ => seg::Boundary::ZeroFluxNeumann,
    })
}

/// Writes the part of a spectrum that `--part` names.
fn write_part(a: &Arguments, z: seg::ComplexImage) -> Outcome<()> {
    let imaginary = a.get("part", "real".to_owned())? == "imaginary";
    a.write(if imaginary { z.imaginary } else { z.real })
}

fn complex_input(a: &Arguments) -> Outcome<seg::ComplexImage> {
    Ok(seg::ComplexImage {
        real: a.input(0)?.cast(),
        imaginary: a.input(1)?.cast(),
    })
}

fn fft_operation(a: &Arguments) -> Outcome<bool> {
    let axis: usize = a.get("axis", 0)?;
    let inverse = a.flag("inverse", false)?;
    let odd = a.flag("odd", false)?;
    match a.operation.as_str() {
        "forward-fft" => with_image!(a.input(0)?, i => write_part(a, seg::forward_fft(&i)?)?),
        "half-forward-fft" => with_image!(a.input(0)?, i => {
            write_part(a, seg::real_to_half_hermitian_forward_fft(&i)?)?;
        }),
        "forward-fft-1d" => with_image!(a.input(0)?, i => {
            write_part(a, seg::forward_fft_1d(&i, axis)?)?;
        }),
        "inverse-fft" => a.write(seg::inverse_fft(&complex_input(a)?)?)?,
        "inverse-fft-1d" => a.write(seg::inverse_fft_1d(&complex_input(a)?, axis)?)?,
        "half-inverse-fft" => {
            a.write(seg::half_hermitian_to_real_inverse_fft(
                &complex_input(a)?,
                odd,
            )?)?;
        }
        "complex-fft" => write_part(a, seg::complex_to_complex_fft(&complex_input(a)?, inverse)?)?,
        "complex-fft-1d" => {
            let z = seg::complex_to_complex_fft_1d(&complex_input(a)?, axis, inverse)?;
            write_part(a, z)?;
        }
        "full-to-half" => write_part(a, seg::full_to_half_hermitian(&complex_input(a)?)?)?,
        "half-to-full" => write_part(a, seg::half_to_full_hermitian(&complex_input(a)?, odd)?)?,
        "fft-shift" => with_image!(a.input(0)?, i => a.write(seg::fft_shift(&i, inverse)?)?),
        "fft-pad" => with_image!(a.input(0)?, i => {
            a.write(seg::fft_pad(&i, a.get("factor", 5)?, boundary(a)?)?)?;
        }),
        _ => return Ok(false),
    }
    Ok(true)
}

fn convolution_operation(a: &Arguments) -> Outcome<bool> {
    let normalize = a.flag("normalize", false)?;
    let options = seg::ConvolutionOptions {
        normalize,
        boundary: boundary(a)?,
        valid: a.flag("valid", false)?,
    };
    let deconvolution = seg::DeconvolutionOptions {
        normalize,
        boundary: boundary(a)?,
    };
    let threshold = a.get("threshold", 1e-4)?;
    let alpha = a.get("alpha", 0.1)?;
    let iterations = a.get("iterations", 1)?;
    match a.operation.as_str() {
        "correlation" => {
            let options = seg::CorrelationOptions {
                required_overlapping_pixels: a.get("overlap", 0)?,
                required_fraction_of_overlapping_pixels: a.get("fraction", 0.0)?,
            };
            let mask = |k: usize| -> Outcome<Option<Image<u8>>> {
                Ok(match a.inputs.get(k) {
                    Some(_) => Some(a.input(k)?.cast()),
                    None => None,
                })
            };
            with_image!(a.input(0)?, f => {
                let moving: Image<f64> = a.input(1)?.cast();
                let (x, y) = (mask(2)?, mask(3)?);
                a.write(seg::masked_fft_normalized_correlation(
                    &f, &moving, x.as_ref(), y.as_ref(), options,
                )?)?;
            });
        }
        "convolution"
        | "fft-convolution"
        | "inverse"
        | "tikhonov"
        | "wiener"
        | "landweber"
        | "projected-landweber"
        | "richardson-lucy" => with_image!(a.input(0)?, i => {
            let k: Image<f64> = a.input(1)?.cast();
            let out = match a.operation.as_str() {
                "convolution" => seg::convolution(&i, &k, options)?,
                "fft-convolution" => seg::fft_convolution(&i, &k, options)?,
                "inverse" => seg::inverse_deconvolution(&i, &k, threshold, deconvolution)?,
                "tikhonov" => {
                    let lambda = a.get("regularization", 0.0)?;
                    seg::tikhonov_deconvolution(&i, &k, lambda, threshold, deconvolution)?
                }
                "wiener" => {
                    let variance = a.get("noise-variance", 0.0)?;
                    seg::wiener_deconvolution(&i, &k, variance, threshold, deconvolution)?
                }
                "landweber" => {
                    seg::landweber_deconvolution(&i, &k, alpha, iterations, deconvolution)?
                }
                "projected-landweber" => seg::projected_landweber_deconvolution(
                    &i, &k, alpha, iterations, deconvolution,
                )?,
                _ => seg::richardson_lucy_deconvolution(&i, &k, iterations, deconvolution)?,
            };
            a.write(out)?;
        }),
        _ => return Ok(false),
    }
    Ok(true)
}

fn main() -> Outcome<()> {
    let a = Arguments::read()?;
    if distance_operation(&a)?
        || label_operation(&a)?
        || march_operation(&a)?
        || fft_operation(&a)?
        || convolution_operation(&a)?
    {
        return Ok(());
    }
    Err(format!("unknown operation {:?}", a.operation).into())
}
