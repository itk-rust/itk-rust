//! Helpers shared by the `grid` modules.

use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, Result};

use crate::parallel::for_each_chunk;

/// The most pixels a filter will produce, as for padding and resampling.
const PIXEL_LIMIT: usize = 1 << 31;

/// Refuses a size with more than [`PIXEL_LIMIT`] pixels.
pub(crate) fn check_output(size: &[usize]) -> Result<()> {
    size.iter()
        .try_fold(1usize, |n, &s| n.checked_mul(s))
        .filter(|&n| n <= PIXEL_LIMIT)
        .map(|_| ())
        .ok_or_else(|| {
            Error::invalid(format!(
                "the result would be too large: {size:?} is more than {PIXEL_LIMIT} pixels"
            ))
        })
}

/// Fails unless there is one value for each axis.
pub(crate) fn check_len(what: &str, ndim: usize, values: usize) -> Result<()> {
    if ndim == values {
        Ok(())
    } else {
        Err(Error::invalid(format!(
            "{what} needs {ndim} values, got {values}"
        )))
    }
}

/// A geometry from all its parts; `direction` is row-major.
pub(crate) fn geometry(
    size: &[usize],
    spacing: &[f64],
    origin: &[f64],
    direction: &[f64],
) -> Result<Geometry> {
    Geometry::new(size)?
        .with_spacing(spacing)?
        .with_origin(origin)?
        .with_direction(direction)
}

/// An image computed from each pixel's index, on all processors.
pub(crate) fn generate<T: Pixel>(
    geometry: Geometry,
    value: impl Fn([usize; MAX_DIM]) -> T + Sync,
) -> Result<Image<T>> {
    check_output(geometry.size())?;
    let mut out = Image::filled(geometry.clone(), T::default())?;
    for_each_chunk(out.data_mut(), |start, chunk| {
        for (k, pixel) in chunk.iter_mut().enumerate() {
            *pixel = value(geometry.index_of(start + k));
        }
    });
    Ok(out)
}

/// The buffer position of an index already known to be inside.
pub(crate) fn position(index: &[usize; MAX_DIM], strides: &[usize; MAX_DIM]) -> usize {
    index.iter().zip(strides).map(|(i, s)| i * s).sum()
}
