//! GIPL (`.gipl`, `.gipl.gz`), the Guy's Image Processing Lab format, as ITK's
//! `GiplImageIO`.

use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::Path;

use flate2::{Compression as Level, read::MultiGzDecoder, write::GzEncoder};
use itk_core::{AnyImage, Error, Pixel, PixelType, Result};

use super::{
    encode_big_endian, fixed, require_axis_aligned, require_default_axes, signed_geometry,
};
use crate::raw::{self, Compression};

const FORMAT: &str = "GIPL";
const HEADER: usize = 256;
/// The magic number ITK writes, and the older one.
const MAGIC: [u32; 2] = [0xefff_e9b0, 0x2ae3_89b8];

const TYPES: [(u16, PixelType); 6] = [
    (8, PixelType::U8),
    (7, PixelType::I8),
    (15, PixelType::I16),
    (16, PixelType::U16),
    (64, PixelType::F32),
    (65, PixelType::F64),
];

fn gzipped(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"))
}

pub(crate) fn read(path: &Path) -> Result<AnyImage> {
    let file = BufReader::new(File::open(path)?);
    let mut reader: Box<dyn Read> = if gzipped(path) {
        Box::new(MultiGzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let header: [u8; HEADER] = fixed(&mut reader, FORMAT)?;
    // Everything is big-endian.
    let short = |at: usize| u16::from_be_bytes([header[at], header[at + 1]]);
    let float = |at: usize| f64::from(f32::read_bytes(&header[at..at + 4], true));
    let double = |at: usize| f64::read_bytes(&header[at..at + 8], true);
    if !MAGIC.contains(&u32::read_bytes(&header[252..256], true)) {
        return Err(Error::format("not a GIPL file"));
    }

    let dims: [usize; 4] = std::array::from_fn(|i| usize::from(short(2 * i)));
    // As in ITK: four axes if the fourth is longer than one, else three if the
    // third is not zero.
    let ndim = if dims[3] > 1 {
        4
    } else if dims[2] > 0 {
        3
    } else {
        2
    };
    let code = short(8);
    let pixel_type = match code {
        // Binary images store a byte for each pixel.
        1 => PixelType::U8,
        144 | 160 | 192 | 193 => return Err(Error::unsupported("multi-component pixels")),
        _ => TYPES
            .iter()
            .find(|(c, _)| *c == code)
            .map(|(_, t)| *t)
            .ok_or_else(|| Error::unsupported(format!("GIPL image type {code}")))?,
    };
    let spacing: [f64; 4] = std::array::from_fn(|i| float(10 + 4 * i));
    let origin: [f64; 4] = std::array::from_fn(|i| double(204 + 8 * i));
    let geometry = signed_geometry(&dims[..ndim], &spacing[..ndim], &origin[..ndim])?;
    raw::read_pixels(reader, Compression::None, pixel_type, true, geometry)
}

pub(crate) fn write(path: &Path, image: &AnyImage) -> Result<()> {
    let geometry = image.geometry();
    let n = geometry.ndim();
    if n < 2 {
        return Err(Error::unsupported("GIPL images are 2D to 4D"));
    }
    require_axis_aligned(geometry, FORMAT)?;
    if n == 4 && geometry.size()[3] == 1 {
        // Read back as 3D, here and in ITK.
        require_default_axes(geometry, 3, FORMAT)?;
    }
    let code = TYPES
        .iter()
        .find(|(_, t)| *t == image.pixel_type())
        .map(|(c, _)| *c)
        .ok_or_else(|| {
            Error::unsupported(format!(
                "ITK's GIPL has no {} pixels; cast the image",
                image.pixel_type()
            ))
        })?;
    let mut header = [0u8; HEADER];
    let mut put = |at: usize, bytes: &[u8]| header[at..at + bytes.len()].copy_from_slice(bytes);
    for (axis, &length) in geometry.size4().iter().enumerate() {
        let length = u16::try_from(length)
            .map_err(|_| Error::unsupported("GIPL axes are limited to 65535"))?;
        put(2 * axis, &length.to_be_bytes());
        let spacing = geometry.spacing().get(axis).copied().unwrap_or(1.0);
        put(10 + 4 * axis, &(spacing as f32).to_be_bytes());
        let origin = geometry.origin().get(axis).copied().unwrap_or(0.0);
        put(204 + 8 * axis, &origin.to_be_bytes());
    }
    put(8, &code.to_be_bytes());
    put(26, b"ITK for Rust");
    put(252, &MAGIC[0].to_be_bytes());

    let payload = encode_big_endian(image);
    let compress = gzipped(path);
    raw::write_atomically(path, |w| {
        if compress {
            let mut encoder = GzEncoder::new(w, Level::default());
            encoder.write_all(&header)?;
            encoder.write_all(&payload)?;
            encoder.finish()?;
        } else {
            w.write_all(&header)?;
            w.write_all(&payload)?;
        }
        Ok(())
    })
}
