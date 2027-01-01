//! 2D grayscale PNG. PNG records no physical geometry.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use itk_core::{AnyImage, Error, Geometry, PixelType, Result};
use png::{BitDepth, ColorType, Decoder, Encoder, Transformations};

use crate::raw;

/// The largest PNG accepted, in pixels.
const PIXEL_LIMIT: u64 = 1 << 28;

pub fn read(path: &Path) -> Result<AnyImage> {
    let mut decoder = Decoder::new(BufReader::new(File::open(path)?));
    decoder.set_transformations(Transformations::EXPAND);
    let bad = |e: png::DecodingError| Error::format(e.to_string());
    let mut reader = decoder.read_info().map_err(bad)?;
    let info = reader.info();
    if u64::from(info.width) * u64::from(info.height) > PIXEL_LIMIT {
        return Err(Error::unsupported("PNG is too large"));
    }
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| Error::unsupported("PNG is too large"))?;
    let mut buffer = vec![0; size];
    let frame = reader.next_frame(&mut buffer).map_err(bad)?;
    if frame.color_type != ColorType::Grayscale {
        return Err(Error::unsupported("only grayscale PNG"));
    }
    let pixel_type = match frame.bit_depth {
        BitDepth::Sixteen => PixelType::U16,
        _ => PixelType::U8,
    };
    let geometry = Geometry::new(&[frame.width as usize, frame.height as usize])?;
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
    raw::write_atomically(path, |w| {
        let mut encoder = Encoder::new(w, width, height);
        encoder.set_color(ColorType::Grayscale);
        encoder.set_depth(depth);
        let mut writer = encoder.write_header().map_err(bad)?;
        writer.write_image_data(&bytes).map_err(bad)?;
        writer.finish().map_err(bad)
    })
}
