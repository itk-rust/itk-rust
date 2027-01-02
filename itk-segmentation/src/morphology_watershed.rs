//! Watersheds by flooding, after F. Meyer, as described by Beare and Lehmann,
//! "The watershed transform in ITK" (Insight Journal, 2006).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use itk_core::{Error, Image, Pixel, Result};

use crate::components::Connectivity;
use crate::morphology_grid::{Grid, buffer, check_ordered, neighbor_steps};
use crate::morphology_labels::connected_component;
use crate::morphology_reconstruction::{h_minima, regional_minima};

/// A queue that yields the lowest level first and, within a level, the pixel
/// that has waited longest.
#[derive(Default)]
struct Flood {
    queue: BinaryHeap<Reverse<(u64, u64, usize)>>,
    count: u64,
}

/// The bits of a number, arranged so that they order as the numbers do.
fn rank(value: f64) -> u64 {
    // Adding zero turns -0.0 into 0.0, which is the same level.
    let bits = (value + 0.0).to_bits();
    if bits >> 63 == 0 {
        bits | 1 << 63
    } else {
        !bits
    }
}

impl Flood {
    fn push(&mut self, level: u64, pixel: usize) -> Result<()> {
        self.queue
            .try_reserve(1)
            .map_err(|_| Error::invalid("out of memory"))?;
        self.queue.push(Reverse((level, self.count, pixel)));
        self.count += 1;
        Ok(())
    }

    fn pop(&mut self) -> Option<(u64, usize)> {
        self.queue.pop().map(|Reverse((level, _, p))| (level, p))
    }
}

/// Floods the image from labelled markers (ITK's
/// `MorphologicalWatershedFromMarkersImageFilter`). Pixels of `markers` that
/// are zero are claimed by the flood.
///
/// With `mark_watershed_line` (ITK's default), a pixel where two labels meet
/// stays 0. Without it every pixel that the flood reaches gets a label.
/// [`Connectivity::Face`] is ITK's `FullyConnected = false`.
///
/// # Errors
///
/// If the markers are on another grid, the image contains NaN, or memory runs
/// out.
pub fn morphological_watershed_from_markers<T: Pixel>(
    image: &Image<T>,
    markers: &Image<u32>,
    mark_watershed_line: bool,
    connectivity: Connectivity,
) -> Result<Image<u32>> {
    check_ordered(image)?;
    if !image.geometry().same_grid(markers.geometry()) {
        return Err(Error::invalid(
            "the image and the markers do not occupy the same physical grid",
        ));
    }
    let grid = Grid::new(image.geometry());
    let steps = neighbor_steps(grid.ndim, connectivity);
    let data = image.data();
    let marker = markers.data();
    let level = |p: usize| rank(data[p].to_f64());
    let mut out = buffer(grid.len, 0u32)?;
    out.copy_from_slice(marker);
    let mut flood = Flood::default();

    if mark_watershed_line {
        // Queued pixels are those next to a label, not yet decided.
        let mut queued = buffer(grid.len, false)?;
        for p in 0..grid.len {
            if marker[p] == 0 {
                continue;
            }
            queued[p] = true;
            let index = grid.index(p);
            for step in &steps {
                if let Some(q) = grid.step(&index, step)
                    && !queued[q]
                    && marker[q] == 0
                {
                    queued[q] = true;
                    flood.push(level(q), q)?;
                }
            }
        }
        while let Some((current, p)) = flood.pop() {
            let index = grid.index(p);
            let mut label = 0;
            let mut meeting = false;
            for step in &steps {
                if let Some(q) = grid.step(&index, step)
                    && out[q] != 0
                {
                    meeting |= label != 0 && out[q] != label;
                    label = out[q];
                }
            }
            if meeting {
                continue;
            }
            out[p] = label;
            for step in &steps {
                if let Some(q) = grid.step(&index, step)
                    && !queued[q]
                {
                    queued[q] = true;
                    flood.push(level(q).max(current), q)?;
                }
            }
        }
    } else {
        for p in 0..grid.len {
            if marker[p] == 0 {
                continue;
            }
            let mut edge = false;
            grid.neighbors(p, &steps, |q| edge |= marker[q] == 0);
            if edge {
                flood.push(level(p), p)?;
            }
        }
        while let Some((current, p)) = flood.pop() {
            let index = grid.index(p);
            for step in &steps {
                if let Some(q) = grid.step(&index, step)
                    && out[q] == 0
                {
                    out[q] = out[p];
                    flood.push(level(q).max(current), q)?;
                }
            }
        }
    }
    Image::new(image.geometry().clone(), out)
}

/// The watershed of an image, usually a gradient magnitude (ITK's
/// `MorphologicalWatershedImageFilter`): the regional minima, after removing
/// those shallower than `level`, are flooded with
/// [`morphological_watershed_from_markers`].
///
/// Basins are numbered from 1 in the order their minima appear. ITK's defaults
/// are `level` 0, `mark_watershed_line` on, and [`Connectivity::Face`].
///
/// # Errors
///
/// If `level` is negative, not finite, or fractional for an integer image, the
/// image contains NaN, or memory runs out.
pub fn morphological_watershed<T: Pixel>(
    image: &Image<T>,
    level: f64,
    mark_watershed_line: bool,
    connectivity: Connectivity,
) -> Result<Image<u32>> {
    let minima = if level == 0.0 {
        regional_minima(image, connectivity, true)?
    } else {
        regional_minima(&h_minima(image, level, connectivity)?, connectivity, true)?
    };
    let markers = connected_component(&minima, connectivity)?.labels;
    // ITK floods the original image, not the filtered one.
    morphological_watershed_from_markers(image, &markers, mark_watershed_line, connectivity)
}
