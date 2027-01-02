//! Bio-Rad confocal images (`.pic`), as ITK's `BioRadImageIO`.
//!
//! The spacing is the magnification divided by the lens in the header, on every
//! axis, which is what ITK reads and writes. Files that calibrate their axes
//! in notes (`AXIS_2`, `AXIS_3`, `AXIS_4`) are refused: ITK ignores the notes
//! of a stack and reads those of a single image in other units, so neither
//! value can be trusted.

use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::Path;

use itk_core::{AnyImage, Error, PixelType, Result};

use super::{fixed, require_axis_aligned, require_default_axes, signed_geometry};
use crate::raw::{self, Compression};

const FORMAT: &str = "Bio-Rad";
const HEADER: usize = 76;
const NOTE: usize = 96;
/// The most notes read.
const NOTE_LIMIT: usize = 4096;
const FILE_ID: u16 = 12345;
/// The largest axis the signed 16-bit fields hold.
const AXIS_LIMIT: usize = 32767;

pub(crate) fn read(path: &Path) -> Result<AnyImage> {
    let mut reader = BufReader::new(File::open(path)?);
    let header: [u8; HEADER] = fixed(&mut reader, FORMAT)?;
    let word = |at: usize| u16::from_le_bytes([header[at], header[at + 1]]);
    if word(54) != FILE_ID {
        return Err(Error::format("not a Bio-Rad PIC file"));
    }
    let size = [word(0), word(2), word(4)].map(usize::from);
    let ndim = if size[2] == 1 { 2 } else { 3 };
    let pixel_type = match word(14) {
        0 => PixelType::U16,
        1 => PixelType::U8,
        other => return Err(Error::unsupported(format!("Bio-Rad byte format {other}"))),
    };
    let lens = i16::from_le_bytes([header[64], header[65]]);
    let mag = f32::from_le_bytes([header[66], header[67], header[68], header[69]]);
    let spacing = f64::from(mag) / f64::from(lens);
    if !(spacing.is_finite() && spacing != 0.0) {
        return Err(Error::format(
            "Bio-Rad magnification and lens give no spacing",
        ));
    }
    let geometry = signed_geometry(&size[..ndim], &[spacing; 3][..ndim], &[0.0; 3][..ndim])?;
    let image = raw::read_pixels(&mut reader, Compression::None, pixel_type, false, geometry)?;
    if header[10..14] != [0; 4] {
        refuse_axis_notes(reader)?;
    }
    Ok(image)
}

/// Walks the chain of notes after the pixels.
fn refuse_axis_notes(mut reader: impl Read) -> Result<()> {
    for _ in 0..NOTE_LIMIT {
        let mut note = Vec::with_capacity(NOTE);
        (&mut reader).take(NOTE as u64).read_to_end(&mut note)?;
        if note.len() < NOTE {
            break;
        }
        let text = &note[16..];
        if [b"AXIS_2", b"AXIS_3", b"AXIS_4"]
            .iter()
            .any(|axis| text.starts_with(*axis))
        {
            return Err(Error::unsupported(
                "Bio-Rad axis calibration notes, which ITK does not read reliably",
            ));
        }
        // The word at byte 2 says whether another note follows.
        if note[2..6] == [0; 4] {
            break;
        }
    }
    Ok(())
}

pub(crate) fn write(path: &Path, image: &AnyImage) -> Result<()> {
    let geometry = image.geometry();
    let n = geometry.ndim();
    if !(2..=3).contains(&n) {
        return Err(Error::unsupported("Bio-Rad images are 2D or 3D"));
    }
    let byte_format: u16 = match image.pixel_type() {
        PixelType::U8 => 1,
        PixelType::U16 => 0,
        other => {
            return Err(Error::unsupported(format!(
                "Bio-Rad holds u8 or u16, not {other}"
            )));
        }
    };
    require_axis_aligned(geometry, FORMAT)?;
    let spacing = geometry.spacing()[0];
    if geometry.spacing().iter().any(|&s| s != spacing)
        || geometry.origin().iter().any(|&o| o != 0.0)
    {
        return Err(Error::unsupported(
            "Bio-Rad records one spacing for all axes and no origin",
        ));
    }
    if n == 3 && geometry.size()[2] == 1 {
        // Read back as 2D, here and in ITK.
        require_default_axes(geometry, 2, FORMAT)?;
    }
    let mag = spacing as f32;
    if !(mag.is_finite() && mag > 0.0) {
        return Err(Error::unsupported("Bio-Rad cannot hold this spacing"));
    }
    let mut header = [0u8; HEADER];
    let mut put = |at: usize, bytes: &[u8]| header[at..at + bytes.len()].copy_from_slice(bytes);
    for (axis, &length) in geometry.size4().iter().take(3).enumerate() {
        let length = u16::try_from(length)
            .ok()
            .filter(|&l| usize::from(l) <= AXIS_LIMIT)
            .ok_or_else(|| Error::unsupported("Bio-Rad axes are limited to 32767"))?;
        put(2 * axis, &length.to_le_bytes());
    }
    put(8, &255u16.to_le_bytes());
    put(14, &byte_format.to_le_bytes());
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        let name = &name.as_bytes()[..name.len().min(31)];
        put(18, name);
    }
    put(54, &FILE_ID.to_le_bytes());
    put(64, &1i16.to_le_bytes());
    put(66, &mag.to_le_bytes());

    let payload = raw::encode(image);
    raw::write_atomically(path, |w| {
        w.write_all(&header)?;
        Ok(w.write_all(&payload)?)
    })
}
