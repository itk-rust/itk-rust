//! MetaImage (`.mha`, `.mhd`), ITK's native format.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Write};
use std::path::Path;

use flate2::{Compression as Level, write::ZlibEncoder};
use itk_core::{AnyImage, Error, Geometry, MAX_DIM, PixelType, Result};

use crate::WriteOptions;
use crate::raw::{self, Compression};

const TYPES: [(&str, PixelType); 8] = [
    ("MET_UCHAR", PixelType::U8),
    ("MET_CHAR", PixelType::I8),
    ("MET_USHORT", PixelType::U16),
    ("MET_SHORT", PixelType::I16),
    ("MET_UINT", PixelType::U32),
    ("MET_INT", PixelType::I32),
    ("MET_FLOAT", PixelType::F32),
    ("MET_DOUBLE", PixelType::F64),
];

/// The fields that are read here.
const FIELDS: [&str; 18] = [
    "BinaryData",
    "BinaryDataByteOrderMSB",
    "CompressedData",
    "DimSize",
    "ElementByteOrderMSB",
    "ElementDataFile",
    "ElementNumberOfChannels",
    "ElementSize",
    "ElementSpacing",
    "ElementType",
    "HeaderSize",
    "NDims",
    "Offset",
    "Orientation",
    "Origin",
    "Position",
    "Rotation",
    "TransformMatrix",
];

/// Whether a word could be what a field is set to: a number or a boolean.
fn is_value(word: &str) -> bool {
    word.parse::<f64>().is_ok()
        || ["true", "false", "t", "f"]
            .iter()
            .any(|b| word.eq_ignore_ascii_case(b))
}

pub fn read(path: &Path) -> Result<AnyImage> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut used = 0;
    let mut fields = HashMap::new();
    let data_file = loop {
        let line = raw::header_line(&mut reader, &mut used)?
            .ok_or_else(|| Error::format("MetaImage header has no ElementDataFile"))?;
        // MetaIO takes `:` as well as `=`.
        let Some((key, value)) = line.split_once(['=', ':']) else {
            // ITK writes a metadata value of several lines as it is, and passes
            // over such lines. A field name followed by nothing but a value has
            // lost its separator, and ignoring that would lose the field.
            let mut words = line.split_whitespace();
            if let Some(word) = words.next().filter(|w| FIELDS.contains(w)) {
                let mut rest = words.peekable();
                if rest.peek().is_some() && rest.all(is_value) {
                    return Err(Error::format(format!(
                        "MetaImage field {word} has no = or :"
                    )));
                }
            }
            continue;
        };
        let (key, value) = (key.trim().to_string(), value.trim().to_string());
        if key == "ElementDataFile" {
            break value;
        }
        fields.insert(key, value);
    };
    let get = |names: &[&str]| {
        names
            .iter()
            .find_map(|n| fields.get(*n).map(String::as_str))
    };
    // As MetaIO reads a boolean: True, T, and 1 are all true.
    let flag = |names: &[&str]| get(names).is_some_and(|v| v.starts_with(['T', 't', '1']));

    if get(&["ElementNumberOfChannels"]).is_some_and(|v| v != "1") {
        return Err(Error::unsupported("multi-component pixels"));
    }
    if get(&["HeaderSize"]).is_some_and(|v| v != "0") {
        return Err(Error::unsupported("MetaImage HeaderSize"));
    }
    if get(&["BinaryData"]).is_some() && !flag(&["BinaryData"]) {
        return Err(Error::unsupported("text MetaImage data"));
    }
    let ndim: usize = get(&["NDims"])
        .and_then(|v| v.parse().ok())
        .filter(|n| (1..=MAX_DIM).contains(n))
        .ok_or_else(|| Error::unsupported("NDims must be 1 to 4"))?;
    let size = raw::numbers::<usize>(
        get(&["DimSize"]).ok_or_else(|| Error::format("no DimSize"))?,
        ndim,
        "DimSize",
    )?;
    let mut geometry = Geometry::new(&size)?;
    if let Some(v) = get(&["ElementSpacing", "ElementSize"]) {
        geometry = geometry.with_spacing(&raw::numbers(v, ndim, "ElementSpacing")?)?;
    }
    if let Some(v) = get(&["Offset", "Position", "Origin"]) {
        geometry = geometry.with_origin(&raw::numbers(v, ndim, "Offset")?)?;
    }
    if let Some(v) = get(&["TransformMatrix", "Rotation", "Orientation"]) {
        // The file lists the direction of axis 0, then of axis 1, and so on.
        let columns = raw::numbers::<f64>(v, ndim * ndim, "TransformMatrix")?;
        let mut rows: Vec<f64> = (0..ndim * ndim)
            .map(|k| columns[(k % ndim) * ndim + k / ndim])
            .collect();
        let mut spacing = geometry.spacing().to_vec();
        raw::unit_columns(&mut spacing, &mut rows)?;
        geometry = geometry.with_spacing(&spacing)?.with_direction(&rows)?;
    }
    let element = get(&["ElementType"]).ok_or_else(|| Error::format("no ElementType"))?;
    let pixel_type = TYPES
        .iter()
        .find(|(n, _)| *n == element)
        .map(|(_, t)| *t)
        .ok_or_else(|| Error::unsupported(format!("ElementType {element}")))?;
    let big_endian = flag(&["BinaryDataByteOrderMSB", "ElementByteOrderMSB"]);
    let compression = if flag(&["CompressedData"]) {
        Compression::Zlib
    } else {
        Compression::None
    };

    if data_file == "LOCAL" {
        raw::read_pixels(reader, compression, pixel_type, big_endian, geometry)
    } else if data_file == "LIST" || data_file.contains('%') {
        Err(Error::unsupported("MetaImage data split across files"))
    } else {
        let file = raw::open_detached(path, &data_file)?;
        raw::read_pixels(file, compression, pixel_type, big_endian, geometry)
    }
}

pub fn write(path: &Path, image: &AnyImage, options: WriteOptions) -> Result<()> {
    let geometry = image.geometry();
    let n = geometry.ndim();
    let join = |v: Vec<String>| v.join(" ");
    let floats = |v: &[f64]| join(v.iter().map(f64::to_string).collect());
    let columns: Vec<f64> = (0..n)
        .flat_map(|c| (0..n).map(move |r| (r, c)))
        .map(|(r, c)| geometry.direction_at(r, c))
        .collect();
    let element = TYPES
        .iter()
        .find(|(_, t)| *t == image.pixel_type())
        .map(|(n, _)| *n)
        .ok_or_else(|| Error::unsupported("pixel type"))?;

    let mut payload = raw::encode(image);
    if options.compress {
        let mut encoder = ZlibEncoder::new(Vec::new(), Level::default());
        encoder.write_all(&payload)?;
        payload = encoder.finish()?;
    }
    let detached = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("mhd"));
    let data_path = path.with_extension(if options.compress { "zraw" } else { "raw" });
    let data_name = if detached {
        data_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| Error::invalid("file name is not UTF-8"))?
    } else {
        "LOCAL"
    };

    let mut header = format!(
        "ObjectType = Image\nNDims = {n}\nBinaryData = True\nBinaryDataByteOrderMSB = False\nCompressedData = {}\n",
        if options.compress { "True" } else { "False" }
    );
    if options.compress {
        header.push_str(&format!("CompressedDataSize = {}\n", payload.len()));
    }
    header.push_str(&format!(
        "TransformMatrix = {}\nOffset = {}\nElementSpacing = {}\nDimSize = {}\nElementType = {element}\nElementDataFile = {data_name}\n",
        floats(&columns),
        floats(geometry.origin()),
        floats(geometry.spacing()),
        join(geometry.size().iter().map(usize::to_string).collect()),
    ));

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
