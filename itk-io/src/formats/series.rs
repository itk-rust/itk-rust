//! Volumes spread over files, as ITK's `ImageSeriesReader`,
//! `ImageSeriesWriter`, and `NumericSeriesFileNames`. DICOM series are in
//! `itk_dicom`.
//!
//! ```no_run
//! use itk_io::formats::series;
//!
//! let files = series::numeric_file_names("slice%03d.mha", 0, 99, 1)?;
//! let volume = series::read(&files)?;
//! # Ok::<(), itk_core::Error>(())
//! ```

use std::path::Path;

use itk_core::{AnyImage, Error, Geometry, Image, MAX_DIM, Pixel, Result, with_image};

use crate::{Format, WriteOptions};

/// The most names [`numeric_file_names`] makes.
const NAME_LIMIT: usize = 1 << 20;
/// The widest number a format may ask for.
const WIDTH_LIMIT: usize = 64;
/// How far, as a part of the distance between slices, a slice may be from its
/// place.
const PLACE_TOLERANCE: f64 = 1e-3;

/// The names a `printf` format gives the numbers `start`, `start + increment`,
/// and so on up to `end`, as ITK's `NumericSeriesFileNames`.
///
/// The format must hold exactly one integer conversion (`%d`, `%i`, or `%u`,
/// with the flags `-`, `0`, `+`, or space, and a width); `%%` is a percent sign.
/// ITK accepts other formats, with undefined results.
///
/// # Errors
///
/// If the format is not of that kind, `increment` is zero, or there would be
/// too many names.
pub fn numeric_file_names(
    format: &str,
    start: u64,
    end: u64,
    increment: u64,
) -> Result<Vec<String>> {
    let bad = || Error::invalid(format!("series format {format:?}"));
    let mut before = String::new();
    let mut after = String::new();
    let mut conversion: Option<(bool, bool, Option<char>, usize)> = None;
    let mut chars = format.chars().peekable();
    while let Some(c) = chars.next() {
        let text = if conversion.is_some() {
            &mut after
        } else {
            &mut before
        };
        if c != '%' {
            text.push(c);
            continue;
        }
        if chars.next_if_eq(&'%').is_some() {
            text.push('%');
            continue;
        }
        if conversion.is_some() {
            return Err(bad());
        }
        let (mut left, mut zero, mut sign) = (false, false, None);
        while let Some(flag) = chars.next_if(|c| matches!(c, '-' | '0' | '+' | ' ')) {
            match flag {
                '-' => left = true,
                '0' => zero = true,
                '+' => sign = Some('+'),
                _ => sign = sign.or(Some(' ')),
            }
        }
        let mut width = 0usize;
        while let Some(digit) = chars.next_if(char::is_ascii_digit) {
            width = width * 10 + digit.to_digit(10).map_or(0, |d| d as usize);
            if width > WIDTH_LIMIT {
                return Err(bad());
            }
        }
        match chars.next() {
            Some('d' | 'i') => {}
            Some('u') => sign = None,
            _ => return Err(bad()),
        }
        conversion = Some((left, zero, sign, width));
    }
    let (left, zero, sign, width) = conversion.ok_or_else(bad)?;
    if increment == 0 {
        return Err(Error::invalid("series increment is zero"));
    }
    if end >= start && (end - start) / increment >= NAME_LIMIT as u64 {
        return Err(Error::invalid("too many series names"));
    }
    let mut names = Vec::new();
    let mut number = Some(start);
    while let Some(n) = number.filter(|&n| n <= end) {
        let sign = sign.map(String::from).unwrap_or_default();
        let digits = n.to_string();
        let pad = width.saturating_sub(sign.len() + digits.len());
        let value = if left {
            format!("{sign}{digits}{}", " ".repeat(pad))
        } else if zero {
            format!("{sign}{}{digits}", "0".repeat(pad))
        } else {
            format!("{}{sign}{digits}", " ".repeat(pad))
        };
        names.push(format!("{before}{value}{after}"));
        number = n.checked_add(increment);
    }
    Ok(names)
}

/// One file's place in a series.
struct Slice {
    size: Vec<usize>,
    spacing: Vec<f64>,
    origin: Vec<f64>,
    direction: Vec<f64>,
}

impl Slice {
    /// A file's geometry, with a 2D image taken as one slice of a volume.
    fn of(geometry: &Geometry) -> Self {
        let n = geometry.ndim();
        let m = n.max(3);
        let mut size = geometry.size().to_vec();
        let mut spacing = geometry.spacing().to_vec();
        let mut origin = geometry.origin().to_vec();
        size.resize(m, 1);
        spacing.resize(m, 1.0);
        origin.resize(m, 0.0);
        let direction = (0..m * m)
            .map(|k| {
                let (r, c) = (k / m, k % m);
                if r < n && c < n {
                    geometry.direction_at(r, c)
                } else if r == c {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        Self {
            size,
            spacing,
            origin,
            direction,
        }
    }

    /// Whether another file can be stacked on this one: the same grid except
    /// for where it is.
    fn matches(&self, other: &Self) -> bool {
        let close = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1e-5)
        };
        // The third spacing of a single slice is replaced by the stack's.
        let axes = if self.size[2] == 1 { 2 } else { 3 };
        self.size == other.size
            && close(&self.spacing[..axes], &other.spacing[..axes])
            && close(&self.direction, &other.direction)
    }

    fn geometry(&self) -> Result<Geometry> {
        Geometry::new(&self.size)?
            .with_spacing(&self.spacing)?
            .with_origin(&self.origin)?
            .with_direction(&self.direction)
    }
}

/// The geometry of one-slice files stacked in order.
fn stack(slices: &[Slice]) -> Result<Slice> {
    let [first, rest @ ..] = slices else {
        return Err(Error::invalid("an image series needs a file"));
    };
    let mut out = Slice {
        size: first.size.clone(),
        spacing: first.spacing.clone(),
        origin: first.origin.clone(),
        direction: first.direction.clone(),
    };
    let Some(last) = rest.last() else {
        return Ok(out);
    };
    out.size[2] = slices.len();
    let m = first.size.len();
    let step: Vec<f64> = last
        .origin
        .iter()
        .zip(&first.origin)
        .map(|(l, f)| (l - f) / rest.len() as f64)
        .collect();
    let length = step.iter().map(|v| v * v).sum::<f64>().sqrt();
    let placed = slices.iter().enumerate().all(|(i, slice)| {
        slice
            .origin
            .iter()
            .zip(&first.origin)
            .zip(&step)
            .all(|((o, f), s)| (o - f - i as f64 * s).abs() <= PLACE_TOLERANCE * length + 1e-6)
    });
    if !placed {
        return Err(Error::unsupported(
            "slices are unevenly spaced or misordered",
        ));
    }
    // Files that say nothing about where they are, as ITK.
    if length <= 1e-6 {
        out.spacing[2] = 1.0;
        return Ok(out);
    }
    let axis: Vec<f64> = (0..m).map(|r| first.direction[r * m + 2]).collect();
    let axis_length = axis.iter().map(|v| v * v).sum::<f64>().sqrt();
    let along: f64 =
        step.iter().zip(&axis).map(|(s, a)| s * a).sum::<f64>() / (length * axis_length);
    if (along.abs() - 1.0).abs() > 1e-5 {
        return Err(Error::unsupported(
            "the slices do not lie along their third axis (a tilted or sheared series)",
        ));
    }
    out.spacing[2] = length;
    if along < 0.0 {
        for r in 0..m {
            out.direction[r * m + 2] = -out.direction[r * m + 2];
        }
    }
    Ok(out)
}

/// The pixels of every image, one after another, which must be of one type.
fn concatenate<T: Pixel>(
    first: &Image<T>,
    images: &[AnyImage],
    geometry: Geometry,
    select: impl Fn(&AnyImage) -> Option<&Image<T>>,
) -> Result<AnyImage>
where
    AnyImage: From<Image<T>>,
{
    let mut data = Vec::with_capacity(first.data().len().saturating_mul(images.len()));
    for image in images {
        let image = select(image)
            .ok_or_else(|| Error::unsupported("the files of a series must have one pixel type"))?;
        data.extend_from_slice(image.data());
    }
    Ok(Image::new(geometry, data)?.into())
}

/// Reads files, in order, as the slices of one image.
///
/// 2D files, or 3D files of one slice, make a volume. As in ITK, the distance
/// between slices and the direction they run in come from the origins of the
/// files, and files that all have one origin are one unit apart. 3D files of
/// several slices that share a grid make a 4D image. Unlike ITK, unevenly
/// spaced slices and slices that do not lie along their third axis are errors,
/// and the files must share a pixel type.
///
/// # Errors
///
/// If there is no file, one cannot be read, or they do not fit together.
pub fn read(files: &[impl AsRef<Path>]) -> Result<AnyImage> {
    let mut images = Vec::new();
    for file in files {
        images.push(crate::read(file)?);
    }
    let slices: Vec<Slice> = images.iter().map(|i| Slice::of(i.geometry())).collect();
    let first = slices
        .first()
        .ok_or_else(|| Error::invalid("an image series needs a file"))?;
    if !slices.iter().all(|s| first.matches(s)) {
        return Err(Error::unsupported(
            "the files of a series differ in size, spacing, or direction",
        ));
    }
    let thin = first.size.len() == 3 && first.size[2] == 1;
    let geometry = if thin || files.len() == 1 {
        stack(&slices)?.geometry()?
    } else {
        let m = first.size.len();
        if m == MAX_DIM {
            return Err(Error::unsupported("a series of 4D images"));
        }
        if !slices.iter().all(|s| s.origin == first.origin) {
            return Err(Error::unsupported(
                "the volumes of a series differ in origin",
            ));
        }
        let mut size = first.size.clone();
        let mut spacing = first.spacing.clone();
        let mut origin = first.origin.clone();
        size.push(slices.len());
        spacing.push(1.0);
        origin.push(0.0);
        let direction = (0..16)
            .map(|k| {
                let (r, c) = (k / 4, k % 4);
                if r < 3 && c < 3 {
                    first.direction[r * 3 + c]
                } else if r == c {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        Slice {
            size,
            spacing,
            origin,
            direction,
        }
        .geometry()?
    };
    macro_rules! join {
        ($first:ident, $variant:ident) => {
            concatenate($first, &images, geometry, |i| match i {
                AnyImage::$variant(i) => Some(i),
                _ => None,
            })
        };
    }
    match images.first() {
        Some(AnyImage::U8(i)) => join!(i, U8),
        Some(AnyImage::I8(i)) => join!(i, I8),
        Some(AnyImage::U16(i)) => join!(i, U16),
        Some(AnyImage::I16(i)) => join!(i, I16),
        Some(AnyImage::U32(i)) => join!(i, U32),
        Some(AnyImage::I32(i)) => join!(i, I32),
        Some(AnyImage::F32(i)) => join!(i, F32),
        Some(AnyImage::F64(i)) => join!(i, F64),
        None => Err(Error::invalid("an image series needs a file")),
    }
}

/// The part of an image at one position along its last axis.
fn part<T: Pixel>(image: &Image<T>, geometry: Geometry, at: usize) -> Result<Image<T>> {
    let n = geometry.len();
    Image::new(geometry, image.data()[at * n..(at + 1) * n].to_vec())
}

/// Writes a 3D image as one file a slice, or a 4D image as one file a volume.
///
/// ITK writes 2D slices, which forget where each one is. Here a slice is a
/// one-slice 3D image that keeps its place, so that [`read`], and ITK's
/// `ImageSeriesReader`, restore the volume; PNG and BMP files, which record no
/// geometry, hold 2D slices.
///
/// # Errors
///
/// If the number of names differs from the number of slices, the geometry of a
/// 4D image cannot be split, or a file cannot be written.
pub fn write(files: &[impl AsRef<Path>], image: &AnyImage, options: WriteOptions) -> Result<()> {
    let geometry = image.geometry();
    let n = geometry.ndim();
    if n < 3 {
        return Err(Error::unsupported(
            "an image series is written from 3D or 4D",
        ));
    }
    let count = geometry.size()[n - 1];
    if files.len() != count {
        return Err(Error::invalid(format!(
            "{count} file names are needed, got {}",
            files.len()
        )));
    }
    if n == 4 {
        let apart = (0..3)
            .all(|i| geometry.direction_at(i, 3) == 0.0 && geometry.direction_at(3, i) == 0.0);
        if !apart
            || geometry.direction_at(3, 3) != 1.0
            || geometry.spacing()[3] != 1.0
            || geometry.origin()[3] != 0.0
        {
            return Err(Error::unsupported(
                "3D files cannot record the spacing, origin, or direction of the fourth axis",
            ));
        }
    }
    for (at, file) in files.iter().enumerate() {
        let file = file.as_ref();
        let flat = n == 3 && matches!(Format::of(file)?, Format::Png | Format::Bmp);
        let m = if flat { 2 } else { 3 };
        let mut size = geometry.size()[..m].to_vec();
        if n == 3 && !flat {
            size[2] = 1;
        }
        let origin: Vec<f64> = (0..m)
            .map(|r| {
                let along = if n == 3 && !flat {
                    geometry.direction_at(r, 2) * geometry.spacing()[2] * at as f64
                } else {
                    0.0
                };
                geometry.origin()[r] + along
            })
            .collect();
        let mut slice = Geometry::new(&size)?
            .with_spacing(&geometry.spacing()[..m])?
            .with_origin(&origin)?;
        if !flat {
            let direction: Vec<f64> = (0..9)
                .map(|k| geometry.direction_at(k / 3, k % 3))
                .collect();
            slice = slice.with_direction(&direction)?;
        }
        let slice: AnyImage = with_image!(image, i => part(i, slice, at)?.into());
        crate::write_with(file, &slice, options)?;
    }
    Ok(())
}
