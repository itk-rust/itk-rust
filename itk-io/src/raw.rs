//! Pixel payloads shared by the formats, and guards against hostile input.

use std::ffi::OsStr;
use std::fs::File;
use std::io::{BufRead, ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use flate2::read::{MultiGzDecoder, ZlibDecoder};
use itk_core::{AnyImage, Error, Geometry, Image, Pixel, PixelType, Result, with_image};

/// The longest text header accepted.
const HEADER_LIMIT: usize = 64 * 1024;

#[derive(Clone, Copy, PartialEq)]
pub enum Compression {
    None,
    Gzip,
    Zlib,
}

/// One header line without its newline, or `None` at end of file.
pub fn header_line(reader: &mut impl BufRead, used: &mut usize) -> Result<Option<String>> {
    let mut line = Vec::new();
    let n = reader
        .take((HEADER_LIMIT - *used) as u64 + 1)
        .read_until(b'\n', &mut line)?;
    if n == 0 {
        return Ok(None);
    }
    *used += n;
    if *used > HEADER_LIMIT {
        return Err(Error::format("header is too long"));
    }
    while line.last().is_some_and(|b| matches!(b, b'\n' | b'\r')) {
        line.pop();
    }
    Ok(Some(String::from_utf8_lossy(&line).into_owned()))
}

/// The data file a header names, which must stay within the header's directory.
pub fn detached_path(header: &Path, name: &str) -> Result<PathBuf> {
    let relative = Path::new(name);
    let safe = relative
        .components()
        .all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
    if !safe || name.is_empty() {
        return Err(Error::unsupported(format!(
            "data file {name:?} must be a relative path inside the header's directory"
        )));
    }
    Ok(header.parent().unwrap_or(Path::new("")).join(relative))
}

/// Makes the columns of a row-major direction matrix unit vectors, moving their
/// lengths into the spacing, so that every pixel stays where the file put it.
pub fn unit_columns(spacing: &mut [f64], direction: &mut [f64]) -> Result<()> {
    let n = spacing.len();
    for (c, step) in spacing.iter_mut().enumerate() {
        let length = (0..n).fold(0.0f64, |sum, r| sum.hypot(direction[r * n + c]));
        if !(length.is_finite() && length > 0.0) {
            return Err(Error::format("an axis direction has no usable length"));
        }
        // Leave rounding noise alone.
        if (length - 1.0).abs() > 1e-6 {
            *step *= length;
            for r in 0..n {
                direction[r * n + c] /= length;
            }
        }
    }
    Ok(())
}

/// Opens the data file a header names, and says which if it cannot.
pub fn open_detached(header: &Path, name: &str) -> Result<File> {
    open_data(&detached_path(header, name)?)
}

/// Opens a file of pixels that a header goes with, and says which if it cannot.
pub fn open_data(path: &Path) -> Result<File> {
    File::open(path).map_err(|e| {
        Error::Io(std::io::Error::new(
            e.kind(),
            format!("{}: {e}", path.display()),
        ))
    })
}

/// Reads exactly the pixels of `geometry`. Never reads or inflates more than
/// one byte past what the header promises.
pub fn read_pixels(
    reader: impl Read,
    compression: Compression,
    pixel_type: PixelType,
    big_endian: bool,
    geometry: Geometry,
) -> Result<AnyImage> {
    let expected = geometry
        .len()
        .checked_mul(pixel_type.size())
        .ok_or_else(|| Error::format("image is too large"))?;
    let bytes = match compression {
        Compression::None => read_up_to(reader, expected)?,
        Compression::Gzip => read_up_to(MultiGzDecoder::new(reader), expected)?,
        Compression::Zlib => read_up_to(ZlibDecoder::new(reader), expected)?,
    };
    if bytes.len() < expected {
        return Err(Error::format(format!(
            "pixel data is truncated: {} of {expected} bytes",
            bytes.len()
        )));
    }
    decode(&bytes, pixel_type, big_endian, geometry)
}

fn read_up_to(reader: impl Read, expected: usize) -> Result<Vec<u8>> {
    // Do not trust the header with a large allocation before data arrives.
    let mut bytes = Vec::with_capacity(expected.min(1 << 26));
    reader.take(expected as u64).read_to_end(&mut bytes)?;
    Ok(bytes)
}

pub fn decode(
    bytes: &[u8],
    pixel_type: PixelType,
    big_endian: bool,
    geometry: Geometry,
) -> Result<AnyImage> {
    fn typed<T: Pixel>(bytes: &[u8], big_endian: bool, geometry: Geometry) -> Result<Image<T>> {
        let data = bytes
            .chunks_exact(T::TYPE.size())
            .map(|c| T::read_bytes(c, big_endian))
            .collect();
        Image::new(geometry, data)
    }
    Ok(match pixel_type {
        PixelType::U8 => typed::<u8>(bytes, big_endian, geometry)?.into(),
        PixelType::I8 => typed::<i8>(bytes, big_endian, geometry)?.into(),
        PixelType::U16 => typed::<u16>(bytes, big_endian, geometry)?.into(),
        PixelType::I16 => typed::<i16>(bytes, big_endian, geometry)?.into(),
        PixelType::U32 => typed::<u32>(bytes, big_endian, geometry)?.into(),
        PixelType::I32 => typed::<i32>(bytes, big_endian, geometry)?.into(),
        PixelType::F32 => typed::<f32>(bytes, big_endian, geometry)?.into(),
        PixelType::F64 => typed::<f64>(bytes, big_endian, geometry)?.into(),
    })
}

/// The pixels as little-endian bytes.
pub fn encode(image: &AnyImage) -> Vec<u8> {
    fn typed<T: Pixel>(image: &Image<T>) -> Vec<u8> {
        let mut out = Vec::with_capacity(image.data().len() * T::TYPE.size());
        for &v in image.data() {
            v.write_le(&mut out);
        }
        out
    }
    with_image!(image, i => typed(i))
}

/// Writes a file through a temporary neighbour, so a failure part way does not
/// leave a truncated image under the requested name.
pub fn write_atomically(
    path: &Path,
    contents: impl FnOnce(&mut std::io::BufWriter<File>) -> Result<()>,
) -> Result<()> {
    let name = path
        .file_name()
        .ok_or_else(|| Error::invalid(format!("{}: not a file name", path.display())))?;
    let (temporary, file) = new_neighbour(path, name)?;
    let result = (|| {
        let mut writer = std::io::BufWriter::new(file);
        contents(&mut writer)?;
        writer.flush()?;
        drop(writer);
        std::fs::rename(&temporary, path)?;
        Ok(())
    })();
    if result.is_err() {
        // The first error is the one worth reporting.
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

/// Creates a file beside `path` that did not exist before, so that nothing
/// already there is written to: not another writer's file, nor the target of a
/// link.
fn new_neighbour(path: &Path, name: &OsStr) -> Result<(PathBuf, File)> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut attempts = 0;
    loop {
        let mut temporary = name.to_os_string();
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        temporary.push(format!(".{}.{serial}.partial", std::process::id()));
        let temporary = path.with_file_name(temporary);
        match File::create_new(&temporary) {
            Ok(file) => return Ok((temporary, file)),
            Err(e) if e.kind() == ErrorKind::AlreadyExists && attempts < 1000 => attempts += 1,
            Err(e) => return Err(e.into()),
        }
    }
}

/// Parses a fixed number of numbers separated by white space.
pub fn numbers<T: std::str::FromStr>(text: &str, count: usize, what: &str) -> Result<Vec<T>> {
    let values: Vec<T> = text
        .split_whitespace()
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| Error::format(format!("{what}: {text:?} is not a list of numbers")))?;
    if values.len() == count {
        Ok(values)
    } else {
        Err(Error::format(format!(
            "{what}: expected {count} values, got {}",
            values.len()
        )))
    }
}
