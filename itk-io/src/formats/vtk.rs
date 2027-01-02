//! Legacy VTK structured points (`.vtk`), as ITK's `VTKImageIO`.

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

use itk_core::{AnyImage, Error, Pixel, PixelType, Result};

use super::{encode_big_endian, require_axis_aligned, signed_geometry};
use crate::raw::{self, Compression};

const FORMAT: &str = "legacy VTK";

const TYPES: [(&str, PixelType); 9] = [
    ("unsigned_char", PixelType::U8),
    ("char", PixelType::I8),
    ("unsigned_short", PixelType::U16),
    ("short", PixelType::I16),
    ("unsigned_int", PixelType::U32),
    ("int", PixelType::I32),
    ("float", PixelType::F32),
    ("double", PixelType::F64),
    // VTK's own name, which ITK does not know.
    ("signed_char", PixelType::I8),
];

/// The next line that is not blank.
fn line(reader: &mut impl BufRead, used: &mut usize) -> Result<String> {
    loop {
        let line = raw::header_line(reader, used)?
            .ok_or_else(|| Error::format("VTK header is truncated"))?;
        if !line.trim().is_empty() {
            return Ok(line);
        }
    }
}

fn three<T: std::str::FromStr>(words: &[&str], what: &str) -> Result<[T; 3]> {
    let values: Vec<T> = raw::numbers(&words.join(" "), 3, what)?;
    <[T; 3]>::try_from(values).map_err(|_| Error::format(what.to_string()))
}

pub(crate) fn read(path: &Path) -> Result<AnyImage> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut used = 0;
    let magic = raw::header_line(&mut reader, &mut used)?.unwrap_or_default();
    if !magic.starts_with("# vtk DataFile Version") {
        return Err(Error::format("not a legacy VTK file"));
    }
    // The second line is a free title, which may be empty.
    raw::header_line(&mut reader, &mut used)?;
    let encoding = line(&mut reader, &mut used)?;
    let binary = match encoding.trim().to_ascii_uppercase().as_str() {
        "BINARY" => true,
        "ASCII" => false,
        _ => return Err(Error::format("VTK file is neither ASCII nor BINARY")),
    };

    let mut structured = false;
    let mut dimensions: Option<[usize; 3]> = None;
    let mut spacing = [1.0f64; 3];
    let mut origin = [0.0f64; 3];
    let mut points: Option<usize> = None;
    let pixel_type = loop {
        let text = line(&mut reader, &mut used)?;
        let words: Vec<&str> = text.split_whitespace().collect();
        let Some((keyword, rest)) = words.split_first() else {
            continue;
        };
        match keyword.to_ascii_uppercase().as_str() {
            "DATASET" => {
                if !matches!(rest, [kind] if kind.eq_ignore_ascii_case("STRUCTURED_POINTS")) {
                    return Err(Error::unsupported(format!(
                        "VTK {text:?}; only STRUCTURED_POINTS is an image"
                    )));
                }
                structured = true;
            }
            "DIMENSIONS" => dimensions = Some(three(rest, "VTK DIMENSIONS")?),
            "SPACING" | "ASPECT_RATIO" => spacing = three(rest, "VTK SPACING")?,
            "ORIGIN" => origin = three(rest, "VTK ORIGIN")?,
            "POINT_DATA" => {
                points = Some(raw::numbers(&rest.join(" "), 1, "VTK POINT_DATA")?[0]);
            }
            "SCALARS" => {
                let (name, components) = match rest {
                    [_, name] => (*name, "1"),
                    [_, name, components] => (*name, *components),
                    _ => return Err(Error::format(format!("VTK {text:?}"))),
                };
                if components != "1" {
                    return Err(Error::unsupported("multi-component pixels"));
                }
                let name = name.to_ascii_lowercase();
                break TYPES
                    .iter()
                    .find(|(n, _)| *n == name)
                    .map(|(_, t)| *t)
                    .ok_or_else(|| Error::unsupported(format!("VTK scalar type {name}")))?;
            }
            // Cell data sits between the points, and the other attributes are
            // not scalar images.
            other => return Err(Error::unsupported(format!("VTK {other}"))),
        }
    };
    if !structured {
        return Err(Error::format("no VTK DATASET"));
    }
    let dimensions = dimensions.ok_or_else(|| Error::format("no VTK DIMENSIONS"))?;
    // As in ITK, one slice is a 2D image; but keep a slice that is placed in z.
    let ndim = if dimensions[2] == 1 && spacing[2] == 1.0 && origin[2] == 0.0 {
        2
    } else {
        3
    };
    let geometry = signed_geometry(&dimensions[..ndim], &spacing[..ndim], &origin[..ndim])?;
    if points != Some(geometry.len()) {
        return Err(Error::format("VTK POINT_DATA does not match DIMENSIONS"));
    }

    if binary {
        // The pixels start after the LOOKUP_TABLE line. ITK lets it be left
        // out, but then where binary pixels start cannot be told.
        let table = line(&mut reader, &mut used)?;
        let keyword = table.split_whitespace().next().unwrap_or_default();
        if !keyword.eq_ignore_ascii_case("LOOKUP_TABLE") {
            return Err(Error::unsupported(
                "binary VTK scalars without LOOKUP_TABLE",
            ));
        }
        raw::read_pixels(reader, Compression::None, pixel_type, true, geometry)
    } else {
        read_ascii(reader, pixel_type, geometry)
    }
}

/// The longest text one value is allowed to take, including white space.
const ASCII_WIDTH: u64 = 64;

fn read_ascii(
    data: impl Read,
    pixel_type: PixelType,
    geometry: itk_core::Geometry,
) -> Result<AnyImage> {
    let limit = (geometry.len() as u64).saturating_mul(ASCII_WIDTH);
    let mut reader = BufReader::new(data.take(limit));
    let integer = !matches!(pixel_type, PixelType::F32 | PixelType::F64);
    let range: (f64, f64) = match pixel_type {
        PixelType::U8 => (0.0, u8::MAX.into()),
        PixelType::I8 => (i8::MIN.into(), i8::MAX.into()),
        PixelType::U16 => (0.0, u16::MAX.into()),
        PixelType::I16 => (i16::MIN.into(), i16::MAX.into()),
        PixelType::U32 => (0.0, u32::MAX.into()),
        PixelType::I32 => (i32::MIN.into(), i32::MAX.into()),
        PixelType::F32 | PixelType::F64 => (f64::NEG_INFINITY, f64::INFINITY),
    };
    let mut bytes = Vec::new();
    let mut count = 0;
    let mut word = Vec::new();
    // The words of a `LOOKUP_TABLE name` line still to be passed over; ITK lets
    // the line be left out.
    let mut table = 0;
    while count < geometry.len() {
        let buffer = reader.fill_buf()?;
        let end = buffer.is_empty();
        let mut used = 0;
        for &b in buffer {
            used += 1;
            if !b.is_ascii_whitespace() {
                word.push(b);
                if word.len() as u64 > ASCII_WIDTH {
                    return Err(Error::format("VTK value is too long"));
                }
            } else if !word.is_empty() {
                break;
            }
        }
        let complete = end || buffer[..used].last().is_some_and(u8::is_ascii_whitespace);
        reader.consume(used);
        if complete && !word.is_empty() {
            if count == 0 && word.eq_ignore_ascii_case(b"LOOKUP_TABLE") {
                table = 2;
            }
            if table > 0 {
                table -= 1;
                word.clear();
                continue;
            }
            let text = String::from_utf8_lossy(&word);
            let value = if integer {
                text.parse::<i64>().map(|v| v as f64).ok()
            } else {
                text.parse::<f64>().ok()
            };
            let value = value
                .filter(|v| !integer || (range.0..=range.1).contains(v))
                .ok_or_else(|| Error::format(format!("VTK value {text:?}")))?;
            value.write_le(&mut bytes);
            count += 1;
            word.clear();
        }
        if end {
            break;
        }
    }
    if count != geometry.len() {
        return Err(Error::format("pixel data is truncated"));
    }
    let doubles = raw::decode(&bytes, PixelType::F64, false, geometry)?;
    Ok(doubles.cast_to(pixel_type))
}

pub(crate) fn write(path: &Path, image: &AnyImage) -> Result<()> {
    let geometry = image.geometry();
    let n = geometry.ndim();
    if !(2..=3).contains(&n) {
        return Err(Error::unsupported("legacy VTK images are 2D or 3D"));
    }
    require_axis_aligned(geometry, FORMAT)?;
    let type_name = TYPES
        .iter()
        .find(|(_, t)| *t == image.pixel_type())
        .map(|(n, _)| *n)
        .ok_or_else(|| Error::unsupported("pixel type"))?;
    let three = |values: &[f64], default: f64| {
        (0..3)
            .map(|a| values.get(a).copied().unwrap_or(default).to_string())
            .collect::<Vec<_>>()
            .join(" ")
    };
    let size = geometry.size4();
    let header = format!(
        "# vtk DataFile Version 3.0\nITK for Rust\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS {} {} {}\nSPACING {}\nORIGIN {}\nPOINT_DATA {}\nSCALARS scalars {type_name} 1\nLOOKUP_TABLE default\n",
        size[0],
        size[1],
        size[2],
        three(geometry.spacing(), 1.0),
        three(geometry.origin(), 0.0),
        geometry.len(),
    );
    let payload = encode_big_endian(image);
    raw::write_atomically(path, |w| {
        w.write_all(header.as_bytes())?;
        Ok(w.write_all(&payload)?)
    })
}
