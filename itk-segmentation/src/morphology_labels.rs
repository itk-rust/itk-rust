//! Labelling connected pixels, and renumbering labels.

use itk_core::{Error, Geometry, Image, Pixel, Result};

use crate::components::{Components, Connectivity};
use crate::morphology_grid::{Grid, buffer, neighbor_steps, push};

/// Numbers the groups of pixels joined through `joins`, in the order their
/// first pixels appear in the image.
fn label(
    geometry: &Geometry,
    connectivity: Connectivity,
    member: impl Fn(usize) -> bool,
    joins: impl Fn(usize, usize) -> bool,
) -> Result<Components> {
    let grid = Grid::new(geometry);
    let steps = neighbor_steps(grid.ndim, connectivity);
    let mut labels = buffer(grid.len, 0u32)?;
    let mut sizes: Vec<usize> = Vec::new();
    let mut stack = Vec::new();
    for seed in 0..grid.len {
        if labels[seed] != 0 || !member(seed) {
            continue;
        }
        let label = u32::try_from(sizes.len() + 1)
            .map_err(|_| Error::unsupported("too many connected components"))?;
        labels[seed] = label;
        stack.push(seed);
        let mut size = 0;
        while let Some(p) = stack.pop() {
            size += 1;
            let index = grid.index(p);
            for step in &steps {
                if let Some(q) = grid.step(&index, step)
                    && labels[q] == 0
                    && member(q)
                    && joins(p, q)
                {
                    labels[q] = label;
                    push(&mut stack, q)?;
                }
            }
        }
        push(&mut sizes, size)?;
    }
    Ok(Components {
        labels: Image::new(geometry.clone(), labels)?,
        count: sizes.len(),
        sizes,
    })
}

/// Labels the connected objects of a mask in the order their first pixels
/// appear, as ITK's `ConnectedComponentImageFilter` does.
///
/// [`connected_components`](crate::connected_components) finds the same
/// objects and numbers them from largest to smallest.
///
/// # Errors
///
/// If there are more objects than `u32` can number, or memory runs out.
pub fn connected_component(mask: &Image<u8>, connectivity: Connectivity) -> Result<Components> {
    let data = mask.data();
    label(mask.geometry(), connectivity, |p| data[p] != 0, |_, _| true)
}

/// Labels regions in which neighbouring values differ by no more than
/// `distance_threshold` (ITK's `ScalarConnectedComponentImageFilter`).
///
/// Every pixel is labelled, unless a `mask` is given: then pixels where it is
/// zero stay 0. Labels run from 1 in the order the regions first appear.
///
/// # Errors
///
/// If the threshold is negative or NaN, the mask is on another grid, there are
/// more regions than `u32` can number, or memory runs out.
pub fn scalar_connected_component<T: Pixel>(
    image: &Image<T>,
    distance_threshold: f64,
    mask: Option<&Image<u8>>,
    connectivity: Connectivity,
) -> Result<Components> {
    if distance_threshold.is_nan() || distance_threshold < 0.0 {
        return Err(Error::invalid(
            "the distance threshold must be zero or positive",
        ));
    }
    if mask.is_some_and(|m| !m.geometry().same_grid(image.geometry())) {
        return Err(Error::invalid(
            "the image and the mask do not occupy the same physical grid",
        ));
    }
    let data = image.data();
    label(
        image.geometry(),
        connectivity,
        |p| mask.is_none_or(|m| m.data()[p] != 0),
        |p, q| (data[p].to_f64() - data[q].to_f64()).abs() <= distance_threshold,
    )
}

/// Renumbers a label image so that labels are consecutive from 1 (ITK's
/// `RelabelComponentImageFilter`). Zero stays background.
///
/// With `sort_by_object_size` (ITK's default) label 1 is the largest object,
/// and equal sizes keep their original order; without it the objects keep their
/// original order. Objects with fewer than `minimum_object_size` pixels become
/// background.
///
/// # Errors
///
/// If a label is not a whole number from 0 to `u32::MAX`, or memory runs out.
/// ITK also takes negative labels; this refuses them.
pub fn relabel_component<T: Pixel>(
    labels: &Image<T>,
    minimum_object_size: usize,
    sort_by_object_size: bool,
) -> Result<Components> {
    let mut sorted = buffer(labels.geometry().len(), 0u32)?;
    for (out, value) in sorted.iter_mut().zip(labels.data()) {
        let v = value.to_f64();
        if !(v >= 0.0 && v <= f64::from(u32::MAX) && v.fract() == 0.0) {
            return Err(Error::invalid(format!("{v} is not a label")));
        }
        *out = v as u32;
    }
    let mut data = buffer(sorted.len(), 0u32)?;
    data.copy_from_slice(&sorted);
    sorted.sort_unstable();
    // (label, pixels) in ascending label order.
    let mut objects: Vec<(u32, usize)> = Vec::new();
    for run in sorted.chunk_by(|a, b| a == b) {
        if run[0] != 0 && run.len() >= minimum_object_size {
            push(&mut objects, (run[0], run.len()))?;
        }
    }
    let sizes_by_label = |objects: &[(u32, usize)]| objects.iter().map(|o| o.1).collect();
    let mut order = objects.clone();
    if sort_by_object_size {
        order.sort_by_key(|&(label, size)| (std::cmp::Reverse(size), label));
    }
    let mut renumber = buffer(objects.len(), 0u32)?;
    for (new, (old, _)) in order.iter().enumerate() {
        // `objects` holds every label in `order`.
        if let Ok(k) = objects.binary_search_by_key(old, |o| o.0) {
            renumber[k] = new as u32 + 1;
        }
    }
    for l in &mut data {
        *l = objects
            .binary_search_by_key(l, |o| o.0)
            .map_or(0, |k| renumber[k]);
    }
    Ok(Components {
        labels: Image::new(labels.geometry().clone(), data)?,
        count: order.len(),
        sizes: sizes_by_label(&order),
    })
}
