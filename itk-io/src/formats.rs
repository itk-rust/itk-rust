//! Further formats of ITK's `IO` modules: legacy VTK, MRC, GIPL, BMP, Bio-Rad,
//! Stimulate, and NIfTI header and image pairs, which [`crate::read`] and
//! [`crate::write()`] reach by file name; image series; and transform files.
//!
//! # Direction
//!
//! Legacy VTK, MRC, GIPL, BMP, Bio-Rad, and Stimulate files record no direction
//! matrix. ITK writes an oblique image to them and silently drops the
//! direction; the writers here refuse one. A mirrored axis that a VTK, GIPL, or
//! Stimulate file records as a negative spacing is read as ITK reads it, as a
//! positive spacing and a reversed axis.

pub(crate) mod biorad;
pub(crate) mod bmp;
pub(crate) mod gipl;
pub(crate) mod mrc;
pub(crate) mod nifti_pair;
pub mod series;
pub(crate) mod stimulate;
pub mod transforms;
pub(crate) mod vtk;

use std::io::Read;

use itk_core::{AnyImage, Error, Geometry, Result};

use crate::raw;

/// How far from the identity a direction may be and still be dropped.
const DIRECTION_TOLERANCE: f64 = 1e-6;

/// Refuses an image whose direction a format cannot record.
pub(crate) fn require_axis_aligned(geometry: &Geometry, format: &str) -> Result<()> {
    let n = geometry.ndim();
    let aligned = (0..n).all(|r| {
        (0..n).all(|c| {
            let identity = if r == c { 1.0 } else { 0.0 };
            (geometry.direction_at(r, c) - identity).abs() <= DIRECTION_TOLERANCE
        })
    });
    if aligned {
        Ok(())
    } else {
        Err(Error::unsupported(format!(
            "{format} records no direction; resample the image to the identity direction, or write .nrrd or .nii"
        )))
    }
}

/// Refuses to drop the geometry of the axes from `first` on, for a format that
/// does not record them.
pub(crate) fn require_default_axes(geometry: &Geometry, first: usize, format: &str) -> Result<()> {
    if geometry.spacing().iter().skip(first).all(|&s| s == 1.0)
        && geometry.origin().iter().skip(first).all(|&o| o == 0.0)
    {
        Ok(())
    } else {
        Err(Error::unsupported(format!(
            "{format} would lose the spacing or origin of the one-pixel axis"
        )))
    }
}

/// A geometry from a file's size, signed spacing, and origin. As in ITK, a
/// negative spacing reverses the axis.
pub(crate) fn signed_geometry(size: &[usize], spacing: &[f64], origin: &[f64]) -> Result<Geometry> {
    let n = size.len();
    let mut direction = vec![0.0; n * n];
    for (axis, s) in spacing.iter().enumerate().take(n) {
        direction[axis * n + axis] = if *s < 0.0 { -1.0 } else { 1.0 };
    }
    let spacing: Vec<f64> = spacing.iter().map(|s| s.abs()).collect();
    Geometry::new(size)?
        .with_spacing(&spacing)?
        .with_origin(origin)?
        .with_direction(&direction)
}

/// Reads a fixed-size header.
pub(crate) fn fixed<const N: usize>(reader: &mut impl Read, format: &str) -> Result<[u8; N]> {
    let mut bytes = [0u8; N];
    reader.read_exact(&mut bytes).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::format(format!("{format} header is truncated"))
        } else {
            e.into()
        }
    })?;
    Ok(bytes)
}

/// Skips exactly `count` bytes.
pub(crate) fn skip(reader: &mut impl Read, count: u64, format: &str) -> Result<()> {
    if std::io::copy(&mut reader.take(count), &mut std::io::sink())? == count {
        Ok(())
    } else {
        Err(Error::format(format!("{format} file is truncated")))
    }
}

/// The pixels as big-endian bytes.
pub(crate) fn encode_big_endian(image: &AnyImage) -> Vec<u8> {
    let mut bytes = raw::encode(image);
    for value in bytes.chunks_exact_mut(image.pixel_type().size()) {
        value.reverse();
    }
    bytes
}
