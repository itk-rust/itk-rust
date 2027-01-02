use itk_core::{Error, Image, MAX_DIM, Result};

use crate::components::{Connectivity, flood};

/// The shape of a structuring element, with a radius in pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Shape {
    /// A square or cube.
    Box,
    /// A disc or ball.
    #[default]
    Ball,
}

fn offsets(ndim: usize, radius: usize, shape: Shape) -> Result<Vec<[isize; MAX_DIM]>> {
    let too_large = || Error::invalid("structuring element is too large");
    // Checked first: the width of an enormous radius overflows.
    if radius > 64 {
        return Err(too_large());
    }
    let width = 2 * radius + 1;
    let count = width
        .checked_pow(ndim as u32)
        .filter(|&n| n <= 1 << 20)
        .ok_or_else(too_large)?;
    let r = radius as isize;
    // The half-pixel makes small balls round instead of diamond-shaped.
    let limit = (radius as f64 + 0.5).powi(2);
    Ok((0..count)
        .map(|mut k| {
            let mut step = [0isize; MAX_DIM];
            for s in step.iter_mut().take(ndim) {
                *s = (k % width) as isize - r;
                k /= width;
            }
            step
        })
        .filter(|s| shape == Shape::Box || s.iter().map(|&v| (v * v) as f64).sum::<f64>() <= limit)
        .collect())
}

/// Whether any pixel under the element, inside the image, is foreground
/// (`target` true) or background (`target` false).
fn any_under(mask: &Image<u8>, radius: usize, shape: Shape, target: bool) -> Result<Vec<bool>> {
    let geometry = mask.geometry();
    let steps = offsets(geometry.ndim(), radius, shape)?;
    let size = geometry.size4();
    let strides = geometry.strides();
    let mut hit = vec![false; geometry.len()];
    itk_filter::for_each_chunk(&mut hit, |start, chunk| {
        for (pixel, h) in chunk.iter_mut().enumerate() {
            let index = geometry.index_of(start + pixel);
            *h = steps.iter().any(|step| {
                let mut neighbor = 0;
                for a in 0..MAX_DIM {
                    match index[a].checked_add_signed(step[a]) {
                        Some(i) if i < size[a] => neighbor += i * strides[a],
                        _ => return false,
                    }
                }
                (mask.data()[neighbor] != 0) == target
            });
        }
    });
    Ok(hit)
}

/// Grows the foreground.
///
/// # Errors
///
/// If the radius is too large.
pub fn dilate(mask: &Image<u8>, radius: usize, shape: Shape) -> Result<Image<u8>> {
    let hit = any_under(mask, radius, shape, true)?;
    Image::new(
        mask.geometry().clone(),
        hit.into_iter().map(u8::from).collect(),
    )
}

/// Shrinks the foreground. Pixels past the border count as foreground, as in
/// ITK, so objects are not eaten from the image edge.
///
/// # Errors
///
/// If the radius is too large.
pub fn erode(mask: &Image<u8>, radius: usize, shape: Shape) -> Result<Image<u8>> {
    let hit = any_under(mask, radius, shape, false)?;
    Image::new(
        mask.geometry().clone(),
        hit.into_iter().map(|b| u8::from(!b)).collect(),
    )
}

/// Erosion then dilation: removes specks and thin bridges.
///
/// # Errors
///
/// If the radius is too large.
pub fn opening(mask: &Image<u8>, radius: usize, shape: Shape) -> Result<Image<u8>> {
    dilate(&erode(mask, radius, shape)?, radius, shape)
}

/// Dilation then erosion: closes small gaps. The work is done with a background
/// margin around the image, as ITK's safe border does, so that objects near the
/// edge do not spread to it.
///
/// # Errors
///
/// If the radius is too large, or so is the image with its margin.
pub fn closing(mask: &Image<u8>, radius: usize, shape: Shape) -> Result<Image<u8>> {
    let geometry = mask.geometry();
    // Refuses a bad radius before an image is padded by it.
    offsets(geometry.ndim(), radius, shape)?;
    let margin = vec![radius; geometry.ndim()];
    let padded = itk_filter::pad(mask, &margin, &margin, 0)?;
    let closed = erode(&dilate(&padded, radius, shape)?, radius, shape)?;
    let inner = itk_filter::region_of_interest(&closed, &margin, geometry.size())?;
    Image::new(geometry.clone(), inner.into_data())
}

/// Fills background regions that do not reach the image border.
///
/// # Errors
///
/// If memory cannot be allocated.
pub fn fill_holes(mask: &Image<u8>) -> Result<Image<u8>> {
    let geometry = mask.geometry();
    let size = geometry.size4();
    let border = (0..geometry.len()).filter(|&o| {
        let index = geometry.index_of(o);
        (0..geometry.ndim()).any(|a| index[a] == 0 || index[a] == size[a] - 1)
    });
    let mut out = vec![1u8; geometry.len()];
    flood(geometry, Connectivity::Face, border, |o| {
        let take = mask.data()[o] == 0 && out[o] == 1;
        if take {
            out[o] = 0;
        }
        take
    });
    Image::new(geometry.clone(), out)
}
