//! NRRD (`.nrrd`, and `.nhdr` with its data beside it).

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::Path;

use flate2::{Compression as Level, write::GzEncoder};
use itk_core::{AnyImage, Error, Geometry, MAX_DIM, Pixel, PixelType, Result};

use crate::WriteOptions;
use crate::raw::{self, Compression};

fn pixel_type(name: &str) -> Result<PixelType> {
    Ok(match name.to_ascii_lowercase().as_str() {
        "signed char" | "int8" | "int8_t" => PixelType::I8,
        "uchar" | "unsigned char" | "uint8" | "uint8_t" => PixelType::U8,
        "short" | "short int" | "signed short" | "signed short int" | "int16" | "int16_t" => {
            PixelType::I16
        }
        "ushort" | "unsigned short" | "unsigned short int" | "uint16" | "uint16_t" => {
            PixelType::U16
        }
        "int" | "signed int" | "int32" | "int32_t" => PixelType::I32,
        "uint" | "unsigned int" | "uint32" | "uint32_t" => PixelType::U32,
        "float" => PixelType::F32,
        "double" => PixelType::F64,
        other => return Err(Error::unsupported(format!("NRRD type {other:?}"))),
    })
}

/// The field names NRRD defines. Another one may be a misspelling of one that
/// places the image.
const FIELDS: [&str; 40] = [
    "axis maxs",
    "axis mins",
    "axismaxs",
    "axismins",
    "block size",
    "blocksize",
    "byte skip",
    "byteskip",
    "centerings",
    "centers",
    "content",
    "data file",
    "datafile",
    "dimension",
    "encoding",
    "endian",
    "kinds",
    "labels",
    "line skip",
    "lineskip",
    "max",
    "measurement frame",
    "min",
    "number",
    "old max",
    "old min",
    "oldmax",
    "oldmin",
    "sample units",
    "sampleunits",
    "sizes",
    "space",
    "space dimension",
    "space directions",
    "space origin",
    "space units",
    "spacings",
    "thicknesses",
    "type",
    "units",
];

/// The signs that turn a NRRD space into LPS.
fn to_lps(space: &str) -> Result<[f64; 3]> {
    match space.to_ascii_lowercase().as_str() {
        "left-posterior-superior" | "lps" => Ok([1.0, 1.0, 1.0]),
        "right-anterior-superior" | "ras" => Ok([-1.0, -1.0, 1.0]),
        "left-anterior-superior" | "las" => Ok([1.0, -1.0, 1.0]),
        other => Err(Error::unsupported(format!("NRRD space {other:?}"))),
    }
}

/// `(a,b,c) (d,e,f)` as vectors of length `n`.
fn vectors(text: &str, n: usize, what: &str) -> Result<Vec<Vec<f64>>> {
    let mut out = Vec::new();
    let mut rest = text.trim();
    while !rest.is_empty() {
        let inner = rest
            .strip_prefix('(')
            .and_then(|r| r.split_once(')'))
            .ok_or_else(|| Error::unsupported(format!("NRRD {what}: {text:?}")))?;
        out.push(raw::numbers(&inner.0.replace(',', " "), n, what)?);
        rest = inner.1.trim_start();
    }
    Ok(out)
}

pub fn read(path: &Path) -> Result<AnyImage> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut used = 0;
    let magic = raw::header_line(&mut reader, &mut used)?.unwrap_or_default();
    if !magic.starts_with("NRRD000") {
        return Err(Error::format("not a NRRD file"));
    }
    let mut fields = HashMap::new();
    while let Some(line) = raw::header_line(&mut reader, &mut used)? {
        if line.is_empty() {
            break;
        }
        // Comments start with #, and key/value pairs use ":=".
        if line.starts_with('#') || line.contains(":=") {
            continue;
        }
        let start = || line.chars().take(40).collect::<String>();
        let Some((key, value)) = line.split_once(':') else {
            return Err(Error::format(format!(
                "NRRD header line {:?} has no colon",
                start()
            )));
        };
        let (key, value) = (key.trim().to_ascii_lowercase(), value.trim().to_string());
        if !FIELDS.contains(&key.as_str()) {
            return Err(Error::unsupported(format!("NRRD field {:?}", start())));
        }
        // The names of the files follow this one, to the end of the header.
        let listed = matches!(key.as_str(), "data file" | "datafile") && value.starts_with("LIST");
        if fields.insert(key, value).is_some() {
            return Err(Error::format(format!("repeated NRRD field {:?}", start())));
        }
        if listed {
            break;
        }
    }
    let get = |names: &[&str]| {
        names
            .iter()
            .find_map(|n| fields.get(*n).map(String::as_str))
    };
    let require = |name: &str| get(&[name]).ok_or_else(|| Error::format(format!("no NRRD {name}")));

    let ndim: usize = require("dimension")?
        .parse()
        .ok()
        .filter(|n| (1..=MAX_DIM).contains(n))
        .ok_or_else(|| Error::unsupported("NRRD dimension must be 1 to 4"))?;
    let size = raw::numbers::<usize>(require("sizes")?, ndim, "sizes")?;
    let mut geometry = Geometry::new(&size)?;
    // Any other kind of axis holds the components of a pixel, not positions,
    // unless there is only one of them.
    let positional = |(axis, kind): (usize, &str)| {
        let one = size.get(axis) == Some(&1);
        ["domain", "space", "time", "none", "???"]
            .iter()
            .any(|k| kind.eq_ignore_ascii_case(k))
            || (one
                && ["scalar", "stub"]
                    .iter()
                    .any(|k| kind.eq_ignore_ascii_case(k)))
    };
    if get(&["kinds"])
        .is_some_and(|kinds| !kinds.split_ascii_whitespace().enumerate().all(positional))
    {
        return Err(Error::unsupported(
            "NRRD axes that are not space or time, such as vector components",
        ));
    }
    let pixel_type = pixel_type(require("type")?)?;

    let bounds = |names: &[&str]| -> Result<Option<Vec<f64>>> {
        let values = get(names)
            .map(|text| raw::numbers::<f64>(text, ndim, names[0]))
            .transpose()?;
        // All "nan" says nothing.
        Ok(values.filter(|v| v.iter().any(|x| x.is_finite())))
    };
    if let Some(directions) = get(&["space directions"]) {
        if bounds(&["spacings"])?.is_some()
            || bounds(&["axis mins", "axismins"])?.is_some()
            || bounds(&["axis maxs", "axismaxs"])?.is_some()
        {
            return Err(Error::unsupported(
                "NRRD space directions beside spacings, axis mins, or axis maxs",
            ));
        }
        let (space_dim, signs) = match get(&["space"]) {
            Some(space) => (3, to_lps(space)?),
            None => (
                require("space dimension")?
                    .parse()
                    .map_err(|_| Error::format("space dimension"))?,
                [1.0; 3],
            ),
        };
        if space_dim != ndim {
            return Err(Error::unsupported(
                "NRRD axes outside space, such as vector components",
            ));
        }
        let sign = |r: usize| signs.get(r).copied().unwrap_or(1.0);
        let axes = vectors(directions, ndim, "space directions")?;
        if axes.len() != ndim {
            return Err(Error::format("space directions count"));
        }
        // Without overflowing or underflowing on the way.
        let spacing: Vec<f64> = axes
            .iter()
            .map(|a| a.iter().fold(0.0f64, |sum, &v| sum.hypot(v)))
            .collect();
        geometry = geometry.with_spacing(&spacing)?;
        let direction: Vec<f64> = (0..ndim * ndim)
            .map(|k| sign(k / ndim) * axes[k % ndim][k / ndim] / spacing[k % ndim])
            .collect();
        geometry = geometry.with_direction(&direction)?;
        if let Some(origin) = get(&["space origin"]) {
            let origin = vectors(origin, ndim, "space origin")?;
            let [origin] = origin.as_slice() else {
                return Err(Error::format("space origin"));
            };
            let origin: Vec<f64> = origin
                .iter()
                .enumerate()
                .map(|(r, v)| sign(r) * v)
                .collect();
            geometry = geometry.with_origin(&origin)?;
        }
    } else {
        // Without space directions the axes run along the physical ones. A
        // space to place them in would be guesswork.
        if get(&["space origin"]).is_some() {
            return Err(Error::unsupported(
                "NRRD space origin without space directions",
            ));
        }
        let spacings = get(&["spacings"]);
        if let Some(spacings) = spacings {
            if get(&["space", "space dimension"]).is_some() {
                return Err(Error::unsupported(
                    "NRRD spacings in a space, without space directions",
                ));
            }
            geometry = geometry.with_spacing(&raw::numbers(spacings, ndim, "spacings")?)?;
        }
        if let Some(mins) = bounds(&["axis mins", "axismins"])? {
            if spacings.is_some() {
                // A cell-centred sample, the default, sits half a step in.
                let centers: Vec<&str> = get(&["centers", "centerings"])
                    .map(|c| c.split_ascii_whitespace().collect())
                    .unwrap_or_default();
                let origin: Vec<f64> = mins
                    .iter()
                    .zip(geometry.spacing())
                    .enumerate()
                    .map(|(a, (&min, step))| match centers.get(a) {
                        _ if !min.is_finite() => 0.0,
                        Some(center) if center.eq_ignore_ascii_case("node") => min,
                        _ => min + step / 2.0,
                    })
                    .collect();
                geometry = geometry.with_origin(&origin)?;
            } else if bounds(&["axis maxs", "axismaxs"])?.is_some() {
                return Err(Error::unsupported(
                    "NRRD axis mins and maxs without spacings",
                ));
            }
        }
    }

    if get(&["line skip", "lineskip", "byte skip", "byteskip"]).is_some_and(|v| v != "0") {
        return Err(Error::unsupported("NRRD line or byte skip"));
    }
    // The words of a value, like the names of fields, are in either case.
    let big_endian = match get(&["endian"]) {
        None => false,
        Some(order) if order.eq_ignore_ascii_case("little") => false,
        Some(order) if order.eq_ignore_ascii_case("big") => true,
        Some(order) => return Err(Error::unsupported(format!("NRRD endian {order:?}"))),
    };
    let encoding = require("encoding")?.to_ascii_lowercase();
    let text = matches!(encoding.as_str(), "ascii" | "text" | "txt");
    if get(&["endian"]).is_none() && pixel_type.size() > 1 && !text {
        return Err(Error::format("no NRRD endian"));
    }
    let detached = match get(&["data file", "datafile"]) {
        Some(name) if name.starts_with("LIST") || name.contains('%') => {
            return Err(Error::unsupported("NRRD data split across files"));
        }
        Some(name) => Some(raw::open_detached(path, name)?),
        None => None,
    };
    let data: Box<dyn Read> = match detached {
        Some(file) => Box::new(file),
        None => Box::new(reader),
    };
    match encoding.as_str() {
        "raw" => raw::read_pixels(data, Compression::None, pixel_type, big_endian, geometry),
        "gzip" | "gz" => {
            raw::read_pixels(data, Compression::Gzip, pixel_type, big_endian, geometry)
        }
        "ascii" | "text" | "txt" => read_ascii(data, pixel_type, geometry),
        other => Err(Error::unsupported(format!("NRRD encoding {other:?}"))),
    }
}

fn read_ascii(data: Box<dyn Read>, pixel_type: PixelType, geometry: Geometry) -> Result<AnyImage> {
    // A generous bound on the text one number needs.
    let limit = (geometry.len() as u64).saturating_mul(32);
    let mut text = String::new();
    data.take(limit).read_to_string(&mut text)?;
    let mut bytes = Vec::new();
    let mut count = 0;
    for word in text.split_ascii_whitespace().take(geometry.len()) {
        let value: f64 = word
            .parse()
            .map_err(|_| Error::format(format!("NRRD value {word:?}")))?;
        value.write_le(&mut bytes);
        count += 1;
    }
    if count != geometry.len() {
        return Err(Error::format("pixel data is truncated"));
    }
    let doubles = raw::decode(&bytes, PixelType::F64, false, geometry)?;
    Ok(doubles.cast_to(pixel_type))
}

pub fn write(path: &Path, image: &AnyImage, options: WriteOptions) -> Result<()> {
    let detached = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("nhdr"));
    let data_path = path.with_extension(if options.compress { "raw.gz" } else { "raw" });
    let data_file = if detached {
        let name = data_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| Error::invalid("file name is not UTF-8"))?;
        // Readers take these for a list or a pattern of several files.
        if name.starts_with("LIST") || name.contains('%') || name.trim() != name {
            return Err(Error::unsupported(format!("NRRD data file name {name:?}")));
        }
        format!("data file: {name}\n")
    } else {
        String::new()
    };
    let geometry = image.geometry();
    let n = geometry.ndim();
    let type_name = match image.pixel_type() {
        PixelType::U8 => "uint8",
        PixelType::I8 => "int8",
        PixelType::U16 => "uint16",
        PixelType::I16 => "int16",
        PixelType::U32 => "uint32",
        PixelType::I32 => "int32",
        PixelType::F32 => "float",
        PixelType::F64 => "double",
    };
    let sizes: Vec<String> = geometry.size().iter().map(usize::to_string).collect();
    let vector = |values: Vec<f64>| {
        let values: Vec<String> = values.iter().map(f64::to_string).collect();
        format!("({})", values.join(","))
    };
    let directions: Vec<String> = (0..n)
        .map(|c| {
            vector(
                (0..n)
                    .map(|r| geometry.direction_at(r, c) * geometry.spacing()[c])
                    .collect(),
            )
        })
        .collect();
    let space = if n == 3 {
        "space: left-posterior-superior".to_string()
    } else {
        format!("space dimension: {n}")
    };
    let header = format!(
        "NRRD0004\ntype: {type_name}\ndimension: {n}\n{space}\nsizes: {}\nspace directions: {}\nkinds: {}\nendian: little\nencoding: {}\nspace origin: {}\n{data_file}\n",
        sizes.join(" "),
        directions.join(" "),
        vec!["domain"; n].join(" "),
        if options.compress { "gzip" } else { "raw" },
        vector(geometry.origin().to_vec()),
    );
    let mut payload = raw::encode(image);
    if options.compress {
        let mut encoder = GzEncoder::new(Vec::new(), Level::default());
        encoder.write_all(&payload)?;
        payload = encoder.finish()?;
    }
    if detached {
        raw::write_atomically(&data_path, |w| Ok(w.write_all(&payload)?))?;
        raw::write_atomically(path, |w| Ok(w.write_all(header.as_bytes())?))
    } else {
        raw::write_atomically(path, |w| {
            w.write_all(header.as_bytes())?;
            Ok(w.write_all(&payload)?)
        })
    }
}
