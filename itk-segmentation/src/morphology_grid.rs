//! Pixel addressing shared by the `morphology_*` modules.

use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, PixelType, Result};

use crate::components::Connectivity;

/// A step from a pixel to another, in pixels along each axis.
pub(crate) type Step = [isize; MAX_DIM];

/// The sizes and strides of a grid.
#[derive(Clone, Copy)]
pub(crate) struct Grid {
    pub(crate) ndim: usize,
    pub(crate) size: [usize; MAX_DIM],
    pub(crate) strides: [usize; MAX_DIM],
    pub(crate) len: usize,
}

impl Grid {
    pub(crate) fn new(geometry: &Geometry) -> Self {
        Self {
            ndim: geometry.ndim(),
            size: geometry.size4(),
            strides: geometry.strides(),
            len: geometry.len(),
        }
    }

    pub(crate) fn index(&self, offset: usize) -> [usize; MAX_DIM] {
        let mut index = [0; MAX_DIM];
        for (a, i) in index.iter_mut().enumerate() {
            *i = offset / self.strides[a] % self.size[a];
        }
        index
    }

    /// The offset of the pixel one `step` from `index`, if it is in the image.
    pub(crate) fn step(&self, index: &[usize; MAX_DIM], step: &Step) -> Option<usize> {
        let mut out = 0;
        for a in 0..MAX_DIM {
            let i = index[a].checked_add_signed(step[a])?;
            if i >= self.size[a] {
                return None;
            }
            out += i * self.strides[a];
        }
        Some(out)
    }

    /// Calls `visit` with each neighbour of `offset` that is in the image, in the
    /// order of `steps`.
    pub(crate) fn neighbors(&self, offset: usize, steps: &[Step], mut visit: impl FnMut(usize)) {
        let index = self.index(offset);
        for step in steps {
            if let Some(q) = self.step(&index, step) {
                visit(q);
            }
        }
    }

    /// Whether the pixel touches the edge of the image.
    pub(crate) fn on_border(&self, offset: usize) -> bool {
        let index = self.index(offset);
        (0..self.ndim).any(|a| index[a] == 0 || index[a] == self.size[a] - 1)
    }
}

/// The steps to a pixel's neighbours, axis 0 varying fastest. Flooding
/// algorithms depend on this order to break ties as ITK does.
pub(crate) fn neighbor_steps(ndim: usize, connectivity: Connectivity) -> Vec<Step> {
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

/// A vector of `len` copies of `value`, failing instead of aborting when there
/// is no memory for it.
pub(crate) fn buffer<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| Error::invalid(format!("cannot allocate {len} pixels")))?;
    data.resize(len, value);
    Ok(data)
}

/// Appends to a work list, failing instead of aborting when there is no memory.
pub(crate) fn push<T>(list: &mut Vec<T>, value: T) -> Result<()> {
    list.try_reserve(1)
        .map_err(|_| Error::invalid("out of memory"))?;
    list.push(value);
    Ok(())
}

/// The smallest value of the pixel type (ITK's `NonpositiveMin`).
pub(crate) fn lowest<T: Pixel>() -> T {
    T::from_f64(match T::TYPE {
        PixelType::F32 => f64::from(f32::MIN),
        PixelType::F64 => f64::MIN,
        _ => f64::NEG_INFINITY,
    })
}

/// The largest value of the pixel type.
pub(crate) fn highest<T: Pixel>() -> T {
    T::from_f64(match T::TYPE {
        PixelType::F32 => f64::from(f32::MAX),
        PixelType::F64 => f64::MAX,
        _ => f64::INFINITY,
    })
}

/// Refuses images that contain NaN, which has no place in an ordering.
pub(crate) fn check_ordered<T: Pixel>(image: &Image<T>) -> Result<()> {
    if image.data().iter().any(|v| v.to_f64().is_nan()) {
        Err(Error::invalid(
            "the image contains NaN, which morphology cannot order",
        ))
    } else {
        Ok(())
    }
}

/// The offset of a seed index.
pub(crate) fn seed_offset(geometry: &Geometry, seed: &[usize]) -> Result<usize> {
    geometry
        .offset(seed)
        .ok_or_else(|| Error::invalid(format!("seed {seed:?} is outside the image")))
}
