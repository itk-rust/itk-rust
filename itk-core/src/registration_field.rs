//! Dense displacement fields, held as one scalar image per component.
//!
//! ITK stores a field as an image of vectors; [`Image`] is scalar, so a
//! [`DisplacementField`] is a grid with one buffer for each physical axis.

use crate::{Error, Geometry, Image, MAX_DIM, Pixel, Point, Result};

/// A displacement, in millimetres along the physical axes, at every pixel of a
/// grid. The number of components equals the dimension of the grid.
#[derive(Clone, Debug, PartialEq)]
pub struct DisplacementField {
    geometry: Geometry,
    components: Vec<Vec<f64>>,
}

impl DisplacementField {
    /// A field of zeros.
    ///
    /// # Errors
    ///
    /// If the memory cannot be allocated.
    pub fn zeros(geometry: Geometry) -> Result<Self> {
        let mut components = Vec::with_capacity(geometry.ndim());
        for _ in 0..geometry.ndim() {
            let mut data = Vec::new();
            data.try_reserve_exact(geometry.len())
                .map_err(|_| Error::invalid("cannot allocate a displacement field"))?;
            data.resize(geometry.len(), 0.0);
            components.push(data);
        }
        Ok(Self {
            geometry,
            components,
        })
    }

    /// A field from its buffers, one per physical axis, index 0 varying fastest.
    ///
    /// # Errors
    ///
    /// If the number of buffers differs from the dimension, or a buffer has
    /// the wrong length.
    pub fn new(geometry: Geometry, components: Vec<Vec<f64>>) -> Result<Self> {
        if components.len() != geometry.ndim()
            || components.iter().any(|c| c.len() != geometry.len())
        {
            return Err(Error::invalid(
                "a displacement field needs one component of the grid's size per dimension",
            ));
        }
        Ok(Self {
            geometry,
            components,
        })
    }

    /// A field from component images on one grid.
    ///
    /// # Errors
    ///
    /// If there are none, their count differs from the dimension, or their
    /// grids differ.
    pub fn from_images<T: Pixel>(images: &[Image<T>]) -> Result<Self> {
        let first = images
            .first()
            .ok_or_else(|| Error::invalid("a displacement field needs components"))?;
        let geometry = first.geometry().clone();
        if images.iter().any(|i| !i.geometry().same_grid(&geometry)) {
            return Err(Error::invalid(
                "displacement field components occupy different grids",
            ));
        }
        let components = images
            .iter()
            .map(|i| i.data().iter().map(|v| v.to_f64()).collect())
            .collect();
        Self::new(geometry, components)
    }

    /// The components as images.
    ///
    /// # Errors
    ///
    /// If the memory cannot be allocated.
    pub fn to_images<T: Pixel>(&self) -> Result<Vec<Image<T>>> {
        self.components
            .iter()
            .map(|c| {
                Image::new(
                    self.geometry.clone(),
                    c.iter().map(|&v| T::from_f64(v)).collect(),
                )
            })
            .collect()
    }

    /// The grid.
    #[must_use]
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    /// The dimension, which is also the number of components.
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.geometry.ndim()
    }

    /// One buffer per physical axis.
    #[must_use]
    pub fn components(&self) -> &[Vec<f64>] {
        &self.components
    }

    /// The buffers, mutably. Their lengths cannot change.
    pub fn components_mut(&mut self) -> impl Iterator<Item = &mut [f64]> {
        self.components.iter_mut().map(Vec::as_mut_slice)
    }

    /// The displacement of one pixel, by buffer position; zero past the end.
    #[must_use]
    pub fn vector(&self, offset: usize) -> Point {
        let mut out = [0.0; MAX_DIM];
        for (o, c) in out.iter_mut().zip(&self.components) {
            *o = c.get(offset).copied().unwrap_or(0.0);
        }
        out
    }

    /// Sets the displacement of one pixel, by buffer position; does nothing
    /// past the end.
    pub fn set_vector(&mut self, offset: usize, value: &Point) {
        for (v, c) in value.iter().zip(&mut self.components) {
            if let Some(c) = c.get_mut(offset) {
                *c = *v;
            }
        }
    }

    /// The displacement at a continuous index by multilinear interpolation, or
    /// `None` more than half a pixel outside the grid.
    #[must_use]
    pub fn sample(&self, index: &Point) -> Option<Point> {
        let ndim = self.ndim();
        let size = self.geometry.size4();
        let strides = self.geometry.strides();
        let mut low = [0usize; MAX_DIM];
        let mut high = [0usize; MAX_DIM];
        let mut fraction = [0.0; MAX_DIM];
        for a in 0..ndim {
            let inside = index[a] >= -0.5 && index[a] < size[a] as f64 - 0.5;
            if !inside {
                return None;
            }
            let x = index[a].clamp(0.0, (size[a] - 1) as f64);
            let floor = x.floor();
            fraction[a] = x - floor;
            low[a] = floor as usize * strides[a];
            high[a] = (floor as usize + 1).min(size[a] - 1) * strides[a];
        }
        let mut value = [0.0; MAX_DIM];
        for corner in 0..1usize << ndim {
            let mut weight = 1.0;
            let mut offset = 0;
            for a in 0..ndim {
                if corner >> a & 1 == 1 {
                    weight *= fraction[a];
                    offset += high[a];
                } else {
                    weight *= 1.0 - fraction[a];
                    offset += low[a];
                }
            }
            if weight > 0.0 {
                for (v, c) in value.iter_mut().zip(&self.components) {
                    *v += weight * c[offset];
                }
            }
        }
        Some(value)
    }

    /// The displacement at a physical point, zero outside the grid.
    #[must_use]
    pub fn displacement_at(&self, point: &Point) -> Point {
        self.sample(&self.geometry.point_to_index(point))
            .unwrap_or([0.0; MAX_DIM])
    }
}
