//! NIfTI-1 header and image pairs (`.hdr` with `.img`, either or both gzipped),
//! as ITK's `NiftiImageIO`.
//!
//! A `.hdr` without the `ni1` magic is an Analyze 7.5 header. Analyze records
//! no orientation that programs agree on, and ITK reads it as if the axes were
//! LPS, so it is refused.

use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use flate2::read::MultiGzDecoder;
use itk_core::{AnyImage, Error, Result};

use crate::{nifti, raw};

/// The header and image file of a pair, named by either of them. The other file
/// is compressed as the named one is.
fn pair(path: &Path) -> Result<(PathBuf, PathBuf, bool)> {
    let gzipped = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));
    let stem = if gzipped {
        path.with_extension("")
    } else {
        path.to_path_buf()
    };
    let upper = stem
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.chars().all(|c| c.is_ascii_uppercase()));
    let with = |extension: &str| {
        let mut name = stem
            .with_extension(if upper {
                extension.to_ascii_uppercase()
            } else {
                extension.to_string()
            })
            .into_os_string();
        if gzipped {
            name.push(".gz");
        }
        PathBuf::from(name)
    };
    let (header, image) = (with("hdr"), with("img"));
    if header.file_name().is_none() || image.file_name().is_none() {
        return Err(Error::invalid("not a file name"));
    }
    Ok((header, image, gzipped))
}

/// Opens a file of a pair, or failing that its compressed or plain twin.
fn open(path: &Path, gzipped: bool) -> Result<Box<dyn Read>> {
    let (path, gzipped) = if path.exists() {
        (path.to_path_buf(), gzipped)
    } else {
        let twin = if gzipped {
            path.with_extension("")
        } else {
            let mut name = path.as_os_str().to_os_string();
            name.push(".gz");
            PathBuf::from(name)
        };
        if twin.exists() {
            (twin, !gzipped)
        } else {
            (path.to_path_buf(), gzipped)
        }
    };
    let file = BufReader::new(raw::open_data(&path)?);
    Ok(if gzipped {
        Box::new(MultiGzDecoder::new(file))
    } else {
        Box::new(file)
    })
}

pub(crate) fn read(path: &Path) -> Result<AnyImage> {
    let (header_path, image_path, gzipped) = pair(path)?;
    let header = nifti::read_header(&mut open(&header_path, gzipped)?)?;
    if header.magic() != b"ni1\0" {
        return Err(Error::unsupported(if header.magic() == b"n+1\0" {
            "a single-file NIfTI-1 header named as a pair"
        } else {
            "Analyze 7.5, which records no usable orientation"
        }));
    }
    let skip = header.offset(0.0..=16_777_216.0)?;
    nifti::pixels(&header, open(&image_path, gzipped)?, skip)
}

pub(crate) fn write(path: &Path, image: &AnyImage) -> Result<()> {
    let (header_path, image_path, gzipped) = pair(path)?;
    let mut header = nifti::header_of(image)?;
    // The pixels start at the beginning of the image file.
    header[108..112].copy_from_slice(&0f32.to_le_bytes());
    header[344..348].copy_from_slice(b"ni1\0");
    let payload = raw::encode(image);
    raw::write_atomically(&image_path, |w| nifti::write_parts(w, gzipped, &[&payload]))?;
    raw::write_atomically(&header_path, |w| nifti::write_parts(w, gzipped, &[&header]))
}
