use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, Result};

/// Which pixels count as neighbours.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Connectivity {
    /// Sharing a face: 4 neighbours in 2D, 6 in 3D. The ITK default.
    #[default]
    Face,
    /// Sharing a face, edge, or corner: 8 in 2D, 26 in 3D.
    Full,
}

/// The index offsets of a pixel's neighbours.
fn neighbor_steps(ndim: usize, connectivity: Connectivity) -> Vec<[isize; MAX_DIM]> {
    (0..3usize.pow(ndim as u32))
        .map(|mut k| {
            let mut step = [0isize; MAX_DIM];
            for s in step.iter_mut().take(ndim) {
                *s = (k % 3) as isize - 1;
                k /= 3;
            }
            step
        })
        .filter(|s| {
            let moved = s.iter().filter(|&&v| v != 0).count();
            match connectivity {
                Connectivity::Face => moved == 1,
                Connectivity::Full => moved > 0,
            }
        })
        .collect()
}

/// Visits everything reachable from the seeds through pixels that `enter`
/// accepts. `enter` must refuse a pixel it has already accepted.
pub(crate) fn flood(
    geometry: &Geometry,
    connectivity: Connectivity,
    seeds: impl IntoIterator<Item = usize>,
    mut enter: impl FnMut(usize) -> bool,
) {
    let steps = neighbor_steps(geometry.ndim(), connectivity);
    let size = geometry.size4();
    let strides = geometry.strides();
    let mut stack: Vec<usize> = seeds.into_iter().filter(|&s| enter(s)).collect();
    while let Some(offset) = stack.pop() {
        let index = geometry.index_of(offset);
        'next: for step in &steps {
            let mut neighbor = 0;
            for a in 0..MAX_DIM {
                match index[a].checked_add_signed(step[a]) {
                    Some(i) if i < size[a] => neighbor += i * strides[a],
                    _ => continue 'next,
                }
            }
            if enter(neighbor) {
                stack.push(neighbor);
            }
        }
    }
}

/// A label map of separate objects.
#[derive(Clone, Debug)]
pub struct Components {
    /// 0 for background; objects are 1.. from largest to smallest.
    pub labels: Image<u32>,
    /// The number of objects.
    pub count: usize,
    /// The number of pixels in each object, label 1 first.
    pub sizes: Vec<usize>,
}

impl Components {
    /// Removes objects with fewer than `minimum` pixels. The remaining labels
    /// stay consecutive.
    #[must_use]
    pub fn remove_smaller_than(mut self, minimum: usize) -> Self {
        self.sizes.retain(|&s| s >= minimum);
        self.count = self.sizes.len();
        let count = self.count;
        for l in self.labels.data_mut() {
            if *l as usize > count {
                *l = 0;
            }
        }
        self
    }
}

/// Labels the connected objects of a mask, largest first.
///
/// # Errors
///
/// If there are more objects than `u32` can number.
pub fn connected_components(mask: &Image<u8>, connectivity: Connectivity) -> Result<Components> {
    let geometry = mask.geometry();
    let mut found = vec![0u32; geometry.len()];
    let mut sizes: Vec<usize> = Vec::new();
    for seed in 0..geometry.len() {
        if mask.data()[seed] == 0 || found[seed] != 0 {
            continue;
        }
        let label = u32::try_from(sizes.len() + 1)
            .map_err(|_| Error::unsupported("too many connected components"))?;
        let mut size = 0;
        flood(geometry, connectivity, [seed], |o| {
            let take = mask.data()[o] != 0 && found[o] == 0;
            if take {
                found[o] = label;
                size += 1;
            }
            take
        });
        sizes.push(size);
    }
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(sizes[i]));
    let mut renumber = vec![0u32; sizes.len() + 1];
    for (new, &old) in order.iter().enumerate() {
        renumber[old + 1] = new as u32 + 1;
    }
    for l in &mut found {
        *l = renumber[*l as usize];
    }
    Ok(Components {
        labels: Image::new(geometry.clone(), found)?,
        count: sizes.len(),
        sizes: order.iter().map(|&i| sizes[i]).collect(),
    })
}

/// Region growing: the pixels in `lower..=upper` that are connected to a seed
/// (ITK's `ConnectedThresholdImageFilter`).
///
/// # Errors
///
/// If a seed is outside the image or the range is empty.
pub fn connected_threshold<T: Pixel>(
    image: &Image<T>,
    seeds: &[Vec<usize>],
    lower: f64,
    upper: f64,
    connectivity: Connectivity,
) -> Result<Image<u8>> {
    let geometry = image.geometry();
    let inside = itk_filter::binary_threshold(image, lower, upper)?;
    let offsets = seeds
        .iter()
        .map(|s| {
            geometry
                .offset(s)
                .ok_or_else(|| Error::invalid(format!("seed {s:?} is outside the image")))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut out = vec![0u8; geometry.len()];
    flood(geometry, connectivity, offsets, |o| {
        let take = inside.data()[o] != 0 && out[o] == 0;
        if take {
            out[o] = 1;
        }
        take
    });
    Image::new(geometry.clone(), out)
}
