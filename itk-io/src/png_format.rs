//! 2D grayscale PNG. Of the physical geometry only the spacing is kept, in the
//! `sCAL` chunk, which ITK reads and writes as millimetres.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use flate2::Crc;
use itk_core::{AnyImage, Error, Geometry, PixelType, Result};
use png::chunk::ChunkType;
use png::{BitDepth, ColorType, Decoder, Encoder, Transformations};

use crate::raw;

/// The largest PNG accepted, in pixels.
const PIXEL_LIMIT: u64 = 1 << 28;

/// The longest `sCAL` chunk read; any two numbers in text fit.
const SCALE_LIMIT: u32 = 1024;

/// The most a deflate stream can expand by.
const MOST_INFLATED: u64 = 1032;

/// The two spacings of `sCAL` data: a unit of 1 (metres) or 2 (radians), then
/// two numbers in text with a zero between.
fn scale(data: &[u8]) -> Option<[f64; 2]> {
    let (&(1 | 2), text) = data.split_first()? else {
        return None;
    };
    let mut parts = text.split(|&b| b == 0);
    let mut number = || {
        std::str::from_utf8(parts.next()?)
            .ok()?
            .parse::<f64>()
            .ok()
            .filter(|n| n.is_normal() && *n > 0.0)
    };
    let spacing = [number()?, number()?];
    parts.next().is_none().then_some(spacing)
}

/// The spacing in the `sCAL` chunk, if there is a usable one before the pixels.
/// ITK ignores one it cannot use, and so does this.
fn spacing(path: &Path) -> Result<Option<[f64; 2]>> {
    let mut reader = BufReader::new(File::open(path)?);
    reader.seek(SeekFrom::Start(8))?;
    loop {
        let mut start = [0u8; 8];
        if reader.read_exact(&mut start).is_err() {
            return Ok(None);
        }
        let [a, b, c, d, kind @ ..] = start;
        let length = u32::from_be_bytes([a, b, c, d]);
        match &kind {
            b"IDAT" | b"IEND" => return Ok(None),
            b"sCAL" if length <= SCALE_LIMIT => {
                // The data, then its checksum.
                let mut data = Vec::new();
                (&mut reader)
                    .take(u64::from(length) + 4)
                    .read_to_end(&mut data)?;
                let Some((data, checksum)) = data.split_last_chunk::<4>() else {
                    return Ok(None);
                };
                let mut crc = Crc::new();
                crc.update(&kind);
                crc.update(data);
                if crc.sum() != u32::from_be_bytes(*checksum) {
                    return Ok(None);
                }
                return Ok(scale(data));
            }
            // The data and its checksum.
            _ => reader.seek_relative(i64::from(length) + 4)?,
        }
    }
}

pub fn read(path: &Path) -> Result<AnyImage> {
    let file = File::open(path)?;
    let length = file.metadata()?.len();
    let mut decoder = Decoder::new(BufReader::new(file));
    decoder.set_transformations(Transformations::EXPAND);
    let bad = |e: png::DecodingError| Error::format(e.to_string());
    let mut reader = decoder.read_info().map_err(bad)?;
    let info = reader.info();
    if u64::from(info.width) * u64::from(info.height) > PIXEL_LIMIT {
        return Err(Error::unsupported("PNG is too large"));
    }
    // A header is not trusted with more memory than the file could fill.
    let bits = info.bits_per_pixel() as u64;
    let stored = u64::from(info.width) * u64::from(info.height) * bits / 8;
    if stored > length.saturating_mul(MOST_INFLATED) {
        return Err(Error::format("PNG pixel data is truncated"));
    }
    // Palettes and transparency expand into much more than is stored.
    if reader.output_color_type().0 != ColorType::Grayscale {
        return Err(Error::unsupported("only grayscale PNG"));
    }
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| Error::unsupported("PNG is too large"))?;
    let mut buffer = vec![0; size];
    let frame = reader.next_frame(&mut buffer).map_err(bad)?;
    let pixel_type = match frame.bit_depth {
        BitDepth::Sixteen => PixelType::U16,
        _ => PixelType::U8,
    };
    let mut geometry = Geometry::new(&[frame.width as usize, frame.height as usize])?;
    if let Some(spacing) = spacing(path)? {
        geometry = geometry.with_spacing(&spacing)?;
    }
    buffer.truncate(frame.buffer_size());
    raw::decode(&buffer, pixel_type, true, geometry)
}

pub fn write(path: &Path, image: &AnyImage) -> Result<()> {
    let (depth, bytes) = match image {
        AnyImage::U8(i) => (BitDepth::Eight, i.data().to_vec()),
        AnyImage::U16(i) => (
            BitDepth::Sixteen,
            i.data().iter().flat_map(|v| v.to_be_bytes()).collect(),
        ),
        other => {
            return Err(Error::unsupported(format!(
                "PNG holds u8 or u16, not {}; window the image to u8 first",
                other.pixel_type()
            )));
        }
    };
    let &[width, height] = image.geometry().size() else {
        return Err(Error::unsupported(
            "PNG holds 2D images; extract a slice first",
        ));
    };
    let side = |v: usize| u32::try_from(v).map_err(|_| Error::unsupported("PNG is too large"));
    let (width, height) = (side(width)?, side(height)?);
    let bad = |e: png::EncodingError| Error::format(e.to_string());
    // Unit 1, then the two spacings, as ITK writes them.
    let spacing = image.geometry().spacing();
    // Very large and small numbers with an exponent, to keep the chunk short.
    let text = |v: f64| {
        if (1e-6..1e21).contains(&v) {
            v.to_string()
        } else {
            format!("{v:e}")
        }
    };
    let scale = format!("\x01{}\0{}", text(spacing[0]), text(spacing[1]));
    raw::write_atomically(path, |w| {
        let mut encoder = Encoder::new(w, width, height);
        encoder.set_color(ColorType::Grayscale);
        encoder.set_depth(depth);
        let mut writer = encoder.write_header().map_err(bad)?;
        writer
            .write_chunk(ChunkType(*b"sCAL"), scale.as_bytes())
            .map_err(bad)?;
        writer.write_image_data(&bytes).map_err(bad)?;
        writer.finish().map_err(bad)
    })
}
