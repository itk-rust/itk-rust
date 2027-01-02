//! Stimulate images (a `.spr` text header beside a `.sdt` file of big-endian
//! pixels), as ITK's `StimulateImageIO`.
//!
//! ITK records in `stimFileName` the path it was given, directories and all.
//! Only its last component is used when that is the header's name with
//! `.sdt`; any other name must be a relative path inside the header's
//! directory.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Write};
use std::path::{Path, PathBuf};

use itk_core::{AnyImage, Error, MAX_DIM, PixelType, Result};

use super::{encode_big_endian, require_axis_aligned, signed_geometry};
use crate::raw::{self, Compression};

const FORMAT: &str = "Stimulate";
/// The most axes a header may list, the extra ones being one pixel long.
const LISTED_LIMIT: usize = 16;

/// ITK reads `LWORD` as 16 bit; it is 32 bit, as ITK writes it.
const TYPES: [(&str, PixelType); 4] = [
    ("BYTE", PixelType::I8),
    ("WORD", PixelType::I16),
    ("LWORD", PixelType::I32),
    ("REAL", PixelType::F32),
];

fn data_path(header: &Path, named: Option<&str>) -> Result<PathBuf> {
    let sibling = header.with_extension("sdt");
    match named {
        Some(name) if Path::new(name).file_name() != sibling.file_name() => {
            raw::detached_path(header, name)
        }
        _ => Ok(sibling),
    }
}

pub(crate) fn read(path: &Path) -> Result<AnyImage> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut used = 0;
    let mut fields = HashMap::new();
    while let Some(line) = raw::header_line(&mut reader, &mut used)? {
        if let Some((key, value)) = line.split_once(':') {
            fields.insert(key.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }
    let get = |name: &str| fields.get(name).map(String::as_str);
    let require = |name: &str| {
        get(&name.to_ascii_lowercase()).ok_or_else(|| Error::format(format!("no Stimulate {name}")))
    };

    let listed: usize = require("numDim")?
        .parse()
        .ok()
        .filter(|n| (1..=LISTED_LIMIT).contains(n))
        .ok_or_else(|| Error::unsupported("Stimulate numDim"))?;
    let mut size = raw::numbers::<usize>(require("dim")?, listed, "dim")?;
    let optional = |name: &str| {
        get(name)
            .map(|v| raw::numbers::<f64>(v, listed, name))
            .transpose()
    };
    let interval = optional("interval")?;
    let fov = optional("fov")?;
    let origin = optional("origin")?;
    let mut spacing: Vec<f64> = match (&interval, &fov) {
        (Some(interval), _) => interval.clone(),
        (None, Some(fov)) => fov.iter().zip(&size).map(|(f, &n)| f / n as f64).collect(),
        (None, None) => vec![1.0; listed],
    };
    // Without an origin, a field of view is centred on zero.
    let mut origin: Vec<f64> = match (origin, &fov) {
        (Some(origin), _) => origin,
        (None, Some(fov)) => {
            if spacing.iter().any(|&s| s < 0.0) {
                return Err(Error::unsupported(
                    "Stimulate negative interval without an origin",
                ));
            }
            fov.iter()
                .zip(&spacing)
                .map(|(f, s)| -(f - s) / 2.0)
                .collect()
        }
        (None, None) => vec![0.0; listed],
    };
    // Trailing one-pixel axes that say nothing about geometry are dropped.
    while size.len() > 2
        && size.last() == Some(&1)
        && (size.len() > MAX_DIM || (spacing.last() == Some(&1.0) && origin.last() == Some(&0.0)))
    {
        size.pop();
        spacing.pop();
        origin.pop();
    }
    if size.len() > MAX_DIM {
        return Err(Error::unsupported(
            "Stimulate images of more than four axes",
        ));
    }
    let data_type = require("dataType")?;
    let pixel_type = TYPES
        .iter()
        .find(|(n, _)| *n == data_type)
        .map(|(_, t)| *t)
        .ok_or_else(|| Error::unsupported(format!("{FORMAT} dataType {data_type:?}")))?;
    if get("endian").is_some_and(|v| !v.eq_ignore_ascii_case("ieee-be")) {
        return Err(Error::unsupported("little-endian Stimulate data"));
    }
    let geometry = signed_geometry(&size, &spacing, &origin)?;
    let data = raw::open_data(&data_path(path, get("stimfilename"))?)?;
    raw::read_pixels(data, Compression::None, pixel_type, true, geometry)
}

pub(crate) fn write(path: &Path, image: &AnyImage) -> Result<()> {
    let geometry = image.geometry();
    let n = geometry.ndim();
    if n < 2 {
        return Err(Error::unsupported("Stimulate images are 2D to 4D"));
    }
    require_axis_aligned(geometry, FORMAT)?;
    let data_type = match image.pixel_type() {
        PixelType::I8 => "BYTE",
        PixelType::I16 => "WORD",
        PixelType::F32 => "REAL",
        other => {
            return Err(Error::unsupported(format!(
                "ITK reads i8, i16, or f32 Stimulate pixels, not {other}; cast the image"
            )));
        }
    };
    let data_path = path.with_extension("sdt");
    let data_name = data_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| Error::invalid("file name is not UTF-8"))?;
    let join = |values: Vec<String>| values.join(" ");
    let floats = |values: &[f64]| join(values.iter().map(f64::to_string).collect());
    let fov: Vec<f64> = geometry
        .size()
        .iter()
        .zip(geometry.spacing())
        .map(|(&n, s)| n as f64 * s)
        .collect();
    let header = format!(
        "numDim: {n}\ndim: {}\norigin: {}\nfov: {}\ninterval: {}\ndataType: {data_type}\nstimFileName: {data_name}\n",
        join(geometry.size().iter().map(usize::to_string).collect()),
        floats(geometry.origin()),
        floats(&fov),
        floats(geometry.spacing()),
    );
    let payload = encode_big_endian(image);
    raw::write_atomically(&data_path, |w| Ok(w.write_all(&payload)?))?;
    raw::write_atomically(path, |w| Ok(w.write_all(header.as_bytes())?))
}
