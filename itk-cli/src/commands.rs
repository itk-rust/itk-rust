use std::io::Write;
use std::path::Path;

use clap::CommandFactory;
use itk_core::interpolate::Interpolation;
use itk_core::transform::{Affine, TransformKind};
use itk_core::{AnyImage, Error, Image, Pixel, Result, with_image};
use itk_filter as filter;
use itk_io::WriteOptions;
use itk_segmentation as segmentation;

use crate::args::{
    Cli, Command, Files, Filter, KindArg, MetricArg, Operation, PhantomArg, Segment,
};

fn save(files: &Files, image: impl Into<AnyImage>) -> Result<()> {
    let options = WriteOptions {
        compress: files.compress,
    };
    itk_io::write_with(&files.output, &image.into(), options)
}

/// A mask from any image: non-zero is foreground.
fn read_mask(path: &Path) -> Result<Image<u8>> {
    let image = itk_io::read(path)?;
    Ok(with_image!(&image, i => i.map(|v| u8::from(v.to_f64() != 0.0))))
}

fn list(values: &[f64]) -> String {
    let v: Vec<String> = values
        .iter()
        .map(|v| {
            let text = format!("{v:.6}");
            let text = text.trim_end_matches('0').trim_end_matches('.');
            if text == "-0" { "0" } else { text }.to_string()
        })
        .collect();
    v.join(" ")
}

/// Reads an image, or one named series of a DICOM directory.
fn read_series_or(path: &Path, series: Option<&str>) -> Result<AnyImage> {
    match series {
        None => itk_io::read(path),
        Some(uid) => itk_io::read_series(path, uid),
    }
}

pub fn execute(cli: Cli, out: &mut impl Write) -> Result<()> {
    let Some(command) = cli.command else {
        write!(out, "{}", Cli::command().render_long_help())?;
        return Ok(());
    };
    match command {
        Command::Info {
            input,
            stats,
            series,
        } => {
            let image = read_series_or(&input, series.as_deref())?;
            let g = image.geometry();
            let size: Vec<String> = g.size().iter().map(usize::to_string).collect();
            writeln!(out, "size:      {}", size.join(" "))?;
            writeln!(out, "spacing:   {}", list(g.spacing()))?;
            writeln!(out, "origin:    {}", list(g.origin()))?;
            writeln!(out, "direction: {}", list(&g.direction()))?;
            writeln!(out, "type:      {}", image.pixel_type())?;
            if stats {
                let s = with_image!(&image, i => filter::statistics(i));
                writeln!(out, "min:       {}", list(&[s.min]))?;
                writeln!(out, "max:       {}", list(&[s.max]))?;
                writeln!(out, "mean:      {}", list(&[s.mean]))?;
                writeln!(out, "sd:        {}", list(&[s.variance.sqrt()]))?;
            }
        }
        Command::Convert {
            files,
            pixel_type,
            series,
        } => {
            let mut image = read_series_or(&files.input, series.as_deref())?;
            if let Some(t) = pixel_type {
                image = image.cast_to(t.parse()?);
            }
            save(&files, image)?;
        }
        Command::Filter(f) => run_filter(f)?,
        Command::Segment(s) => run_segment(s, out)?,
        Command::Register {
            fixed,
            moving,
            output,
            transform_out,
            kind,
            metric,
            center_init,
            iterations,
        } => {
            let fixed = itk_io::read(fixed)?;
            let moving = itk_io::read(moving)?;
            let options = itk_registration::Options {
                transform: match kind {
                    KindArg::Translation => TransformKind::Translation,
                    KindArg::Rigid => TransformKind::Rigid,
                    KindArg::Affine => TransformKind::Affine,
                },
                metric: match metric {
                    MetricArg::MeanSquares => itk_registration::Metric::MeanSquares,
                    MetricArg::Correlation => itk_registration::Metric::Correlation,
                },
                iterations,
                initialize_centers: center_init,
                ..Default::default()
            };
            let result =
                itk_registration::register(&fixed.cast::<f32>(), &moving.cast::<f32>(), &options)?;
            writeln!(out, "parameters: {}", list(result.transform.parameters()))?;
            writeln!(out, "center:     {}", list(result.transform.center()))?;
            writeln!(out, "metric:     {:.6}", result.metric)?;
            writeln!(out, "iterations: {}", result.iterations)?;
            if let Some(path) = transform_out {
                itk_io::transform_file::write(path, &result.affine)?;
            }
            if let Some(path) = output {
                let aligned: AnyImage = with_image!(&moving, m => filter::resample(
                    m,
                    fixed.geometry(),
                    &result.affine,
                    Interpolation::Linear,
                    Default::default(),
                )?
                .into());
                itk_io::write(path, &aligned)?;
            }
        }
        Command::Apply {
            reference,
            transform,
            files,
            nearest,
            default_value,
        } => {
            let reference = itk_io::read(reference)?;
            let input = itk_io::read(&files.input)?;
            let map = match transform {
                Some(path) => itk_io::transform_file::read(path)?,
                None => Affine::identity(input.geometry().ndim()),
            };
            let interpolation = if nearest {
                Interpolation::Nearest
            } else {
                Interpolation::Linear
            };
            let output: AnyImage = with_image!(&input, i => filter::resample(
                i,
                reference.geometry(),
                &map,
                interpolation,
                Pixel::from_f64(default_value),
            )?
            .into());
            save(&files, output)?;
        }
        Command::Compare { first, second } => {
            let a = itk_io::read(first)?;
            let b = itk_io::read(second)?;
            let overlaps =
                with_image!(&a, a => with_image!(&b, b => segmentation::label_overlap(a, b)))?;
            writeln!(out, "label  first  second  dice    jaccard")?;
            for (label, o) in overlaps {
                writeln!(
                    out,
                    "{label:<6} {:<6} {:<7} {:.4}  {:.4}",
                    o.first,
                    o.second,
                    o.dice(),
                    o.jaccard()
                )?;
            }
        }
        Command::Fake {
            phantom,
            output,
            size,
            noise,
            seed,
            labels,
            dicom,
        } => fake(
            phantom,
            &output,
            &size,
            noise,
            seed,
            labels.as_deref(),
            dicom,
        )?,
    }
    Ok(())
}

fn run_filter(f: Filter) -> Result<()> {
    /// Runs a filter generic over the pixel type on whatever was read.
    macro_rules! on {
        ($files:expr, $i:ident => $body:expr) => {{
            let input = itk_io::read(&$files.input)?;
            let output: AnyImage = with_image!(&input, $i => $body.into());
            save(&$files, output)
        }};
    }
    match f {
        Filter::Gaussian { files, sigma } => on!(files, i => filter::gaussian(i, sigma)?),
        Filter::Median { files, radius } => on!(files, i => filter::median(i, radius)?),
        Filter::Mean { files, radius } => on!(files, i => filter::mean(i, radius)?),
        Filter::Gradient { files, sigma } => {
            on!(files, i => filter::gradient_magnitude(i, sigma)?)
        }
        Filter::Laplacian { files } => on!(files, i => filter::laplacian(i)?),
        Filter::Threshold {
            files,
            lower,
            upper,
        } => {
            if lower.is_none() && upper.is_none() {
                return Err(Error::invalid("give --lower, --upper, or both"));
            }
            let lower = lower.unwrap_or(f64::NEG_INFINITY);
            let upper = upper.unwrap_or(f64::INFINITY);
            on!(files, i => filter::binary_threshold(i, lower, upper)?)
        }
        Filter::Window {
            files,
            center,
            width,
        } => on!(files, i => filter::intensity_window(i, center, width, 0u8, 255u8)?),
        Filter::Rescale { files, min, max } => {
            if !(min.is_finite() && max.is_finite()) {
                return Err(Error::invalid("--min and --max must be finite numbers"));
            }
            on!(files, i => rescale(i, min, max))
        }
        Filter::Resample {
            files,
            spacing,
            nearest,
        } => {
            let interpolation = if nearest {
                Interpolation::Nearest
            } else {
                Interpolation::Linear
            };
            on!(files, i => filter::resample_spacing(i, &spacing, interpolation)?)
        }
        Filter::Crop { files, start, size } => {
            on!(files, i => filter::region_of_interest(i, &start, &size)?)
        }
        Filter::Shrink { files, factor } => on!(files, i => filter::bin_shrink(i, &factor)?),
        Filter::Flip { files, axis } => on!(files, i => filter::flip(i, axis)?),
        Filter::Slice { files, axis, index } => on!(files, i => {
            let middle = i.geometry().size().get(axis).map_or(0, |n| n / 2);
            filter::extract_slice(i, axis, index.unwrap_or(middle))?
        }),
        Filter::Mip { files, axis } => {
            on!(files, i => filter::maximum_intensity_projection(i, axis)?)
        }
    }
}

fn rescale<T: Pixel>(image: &Image<T>, minimum: f64, maximum: f64) -> Image<T> {
    filter::rescale_intensity(image, T::from_f64(minimum), T::from_f64(maximum))
}

fn run_segment(s: Segment, out: &mut impl Write) -> Result<()> {
    match s {
        Segment::Otsu { files, bins } => {
            let input = itk_io::read(&files.input)?;
            let (mask, threshold) = with_image!(&input, i => segmentation::otsu(i, bins))?;
            writeln!(out, "threshold: {}", list(&[threshold]))?;
            save(&files, mask)
        }
        Segment::Connected {
            files,
            full,
            min_size,
        } => {
            let connectivity = if full {
                segmentation::Connectivity::Full
            } else {
                segmentation::Connectivity::Face
            };
            let found =
                segmentation::connected_components(&read_mask(&files.input)?, connectivity)?
                    .remove_smaller_than(min_size);
            writeln!(out, "objects: {}", found.count)?;
            save(&files, found.labels)
        }
        Segment::Grow {
            files,
            seed,
            lower,
            upper,
        } => {
            let seeds = seed
                .iter()
                .map(|s| {
                    s.split(',')
                        .map(|v| v.trim().parse::<usize>())
                        .collect::<std::result::Result<Vec<_>, _>>()
                        .map_err(|_| Error::invalid(format!("seed {s:?}; use x,y,z")))
                })
                .collect::<Result<Vec<_>>>()?;
            let input = itk_io::read(&files.input)?;
            let mask = with_image!(&input, i => segmentation::connected_threshold(
                i,
                &seeds,
                lower,
                upper,
                segmentation::Connectivity::Face,
            ))?;
            save(&files, mask)
        }
        Segment::Morphology {
            operation,
            files,
            radius,
        } => {
            let mask = read_mask(&files.input)?;
            let shape = segmentation::Shape::Ball;
            let result = match operation {
                Operation::Dilate => segmentation::dilate(&mask, radius, shape),
                Operation::Erode => segmentation::erode(&mask, radius, shape),
                Operation::Open => segmentation::opening(&mask, radius, shape),
                Operation::Close => segmentation::closing(&mask, radius, shape),
            }?;
            save(&files, result)
        }
        Segment::FillHoles { files } => {
            let mask = segmentation::fill_holes(&read_mask(&files.input)?)?;
            save(&files, mask)
        }
    }
}

fn fake(
    phantom: PhantomArg,
    output: &Path,
    size: &[usize],
    noise: f64,
    seed: u64,
    labels: Option<&Path>,
    dicom: bool,
) -> Result<()> {
    fn exact<const N: usize>(size: &[usize], default: [usize; N]) -> Result<[usize; N]> {
        if size.is_empty() {
            Ok(default)
        } else {
            size.try_into()
                .map_err(|_| Error::invalid(format!("this phantom needs --size with {N} values")))
        }
    }
    let (image, truth): (AnyImage, Option<Image<u8>>) = match phantom {
        PhantomArg::HeadCt | PhantomArg::ChestCt => {
            let size = exact(size, [128, 128, 64])?;
            let make = if matches!(phantom, PhantomArg::HeadCt) {
                itk_fake::head_ct
            } else {
                itk_fake::chest_ct
            };
            let p = make(size, noise, seed)?;
            (p.image.into(), Some(p.labels))
        }
        PhantomArg::SheppLogan => (
            itk_fake::shepp_logan(exact(size, [256, 256])?)?.into(),
            None,
        ),
        PhantomArg::Sphere => {
            let size = if size.is_empty() {
                &[64, 64, 64][..]
            } else {
                size
            };
            let radius = size.iter().min().copied().unwrap_or(0) as f64 / 4.0;
            (itk_fake::sphere(size, radius, 1000)?.into(), None)
        }
        PhantomArg::Checkerboard => {
            let size = if size.is_empty() {
                &[256, 256][..]
            } else {
                size
            };
            (itk_fake::checkerboard(size, 32)?.into(), None)
        }
    };
    if let Some(path) = labels {
        let truth = truth.ok_or_else(|| Error::invalid("only the CT phantoms have labels"))?;
        itk_io::write(path, &truth.into())?;
    }
    if dicom {
        let info = itk_io::dicom::SeriesInfo {
            modality: "CT".into(),
            ..Default::default()
        };
        itk_io::dicom::write_series(output, &image.cast::<i16>(), &info)
    } else {
        itk_io::write(output, &image)
    }
}
