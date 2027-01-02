use crate::{Error, Result};

/// The largest supported image dimension.
pub const MAX_DIM: usize = 4;

/// A physical point or continuous index. Components past the image dimension
/// are zero.
pub type Point = [f64; MAX_DIM];

type Matrix = [[f64; MAX_DIM]; MAX_DIM];

/// Where an image's pixels are: size, spacing, origin, and direction.
///
/// `point = origin + direction * (spacing * index)`, in millimetres, LPS.
#[derive(Clone, Debug, PartialEq)]
pub struct Geometry {
    ndim: usize,
    size: [usize; MAX_DIM],
    spacing: Point,
    origin: Point,
    /// `direction[row][column]`; column `c` is the physical direction of axis `c`.
    direction: Matrix,
    inverse: Matrix,
    len: usize,
}

impl Geometry {
    /// A grid with unit spacing, zero origin, and identity direction.
    ///
    /// # Errors
    ///
    /// If there are zero or more than [`MAX_DIM`] axes, an axis is empty, or
    /// the number of pixels overflows.
    pub fn new(size: &[usize]) -> Result<Self> {
        let ndim = size.len();
        if ndim == 0 || ndim > MAX_DIM {
            return Err(Error::unsupported(format!(
                "image dimension {ndim}; 1 to {MAX_DIM} are supported"
            )));
        }
        if size.contains(&0) {
            return Err(Error::invalid(format!("empty axis in size {size:?}")));
        }
        let len = size
            .iter()
            .try_fold(1usize, |n, &s| n.checked_mul(s))
            .filter(|&n| n <= isize::MAX as usize / 8)
            .ok_or_else(|| Error::invalid(format!("size {size:?} is too large")))?;
        let mut all = [1; MAX_DIM];
        all[..ndim].copy_from_slice(size);
        Ok(Self {
            ndim,
            size: all,
            spacing: [1.0; MAX_DIM],
            origin: [0.0; MAX_DIM],
            direction: identity(),
            inverse: identity(),
            len,
        })
    }

    /// Sets the distance between pixel centres along each axis.
    ///
    /// # Errors
    ///
    /// If the count differs from the dimension, or a value is not positive, finite,
    /// and large enough to hold at full precision.
    pub fn with_spacing(mut self, spacing: &[f64]) -> Result<Self> {
        self.check_len("spacing", spacing.len())?;
        if !spacing.iter().all(|s| s.is_normal() && *s > 0.0) {
            return Err(Error::invalid(format!(
                "spacing {spacing:?} must be positive and finite"
            )));
        }
        self.spacing[..self.ndim].copy_from_slice(spacing);
        Ok(self)
    }

    /// Sets the physical position of the centre of pixel zero.
    ///
    /// # Errors
    ///
    /// If the count differs from the dimension, or a value is not finite.
    pub fn with_origin(mut self, origin: &[f64]) -> Result<Self> {
        self.check_len("origin", origin.len())?;
        if !origin.iter().all(|v| v.is_finite()) {
            return Err(Error::invalid(format!("origin {origin:?} is not finite")));
        }
        self.origin[..self.ndim].copy_from_slice(origin);
        Ok(self)
    }

    /// Sets the direction matrix from `ndim * ndim` values in row-major order.
    ///
    /// # Errors
    ///
    /// If the count is wrong, or the matrix is not finite and invertible.
    pub fn with_direction(mut self, direction: &[f64]) -> Result<Self> {
        let n = self.ndim;
        if direction.len() != n * n {
            return Err(Error::invalid(format!(
                "direction needs {} values, got {}",
                n * n,
                direction.len()
            )));
        }
        if !direction.iter().all(|v| v.is_finite()) {
            return Err(Error::invalid(format!(
                "direction {direction:?} is not finite"
            )));
        }
        let mut m = identity();
        for (r, row) in direction.chunks_exact(n).enumerate() {
            m[r][..n].copy_from_slice(row);
        }
        self.inverse = invert(&m)
            .ok_or_else(|| Error::invalid(format!("direction {direction:?} is singular")))?;
        self.direction = m;
        Ok(self)
    }

    fn check_len(&self, what: &str, len: usize) -> Result<()> {
        if len == self.ndim {
            Ok(())
        } else {
            Err(Error::invalid(format!(
                "{what} needs {} values, got {len}",
                self.ndim
            )))
        }
    }

    /// The image dimension.
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.ndim
    }

    /// The number of pixels along each axis.
    #[must_use]
    pub fn size(&self) -> &[usize] {
        &self.size[..self.ndim]
    }

    /// The size padded with ones to [`MAX_DIM`] axes.
    #[must_use]
    pub fn size4(&self) -> [usize; MAX_DIM] {
        self.size
    }

    /// The distance between pixel centres along each axis.
    #[must_use]
    pub fn spacing(&self) -> &[f64] {
        &self.spacing[..self.ndim]
    }

    /// The physical position of pixel zero.
    #[must_use]
    pub fn origin(&self) -> &[f64] {
        &self.origin[..self.ndim]
    }

    /// The direction matrix, row-major.
    #[must_use]
    pub fn direction(&self) -> Vec<f64> {
        (0..self.ndim)
            .flat_map(|r| self.direction[r][..self.ndim].to_vec())
            .collect()
    }

    /// One element of the direction matrix.
    #[must_use]
    pub fn direction_at(&self, row: usize, column: usize) -> f64 {
        self.direction[row][column]
    }

    /// The number of pixels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always false: a geometry has at least one pixel.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// The distance in the pixel buffer between neighbours along each axis.
    #[must_use]
    pub fn strides(&self) -> [usize; MAX_DIM] {
        let mut strides = [1; MAX_DIM];
        for a in 1..MAX_DIM {
            strides[a] = strides[a - 1] * self.size[a - 1];
        }
        strides
    }

    /// The buffer position of an index, or `None` if it is outside.
    #[must_use]
    pub fn offset(&self, index: &[usize]) -> Option<usize> {
        if index.len() != self.ndim || index.iter().zip(&self.size).any(|(i, s)| i >= s) {
            return None;
        }
        let strides = self.strides();
        Some(index.iter().zip(strides).map(|(i, s)| i * s).sum())
    }

    /// The index at a buffer position; the inverse of [`Geometry::offset`].
    #[must_use]
    pub fn index_of(&self, mut offset: usize) -> [usize; MAX_DIM] {
        let mut index = [0; MAX_DIM];
        for (i, &s) in index.iter_mut().zip(&self.size) {
            *i = offset % s;
            offset /= s;
        }
        index
    }

    /// The physical point of a continuous index.
    #[must_use]
    pub fn index_to_point(&self, index: &[f64]) -> Point {
        let mut point = self.origin;
        for (r, p) in point.iter_mut().enumerate().take(self.ndim) {
            for (c, i) in index.iter().enumerate().take(self.ndim) {
                *p += self.direction[r][c] * self.spacing[c] * i;
            }
        }
        point
    }

    /// The physical point of the pixel at a buffer position.
    #[must_use]
    pub fn point_of(&self, offset: usize) -> Point {
        let index = self.index_of(offset);
        self.index_to_point(&index.map(|i| i as f64))
    }

    /// The continuous index of a physical point.
    #[must_use]
    pub fn point_to_index(&self, point: &Point) -> Point {
        let mut index = [0.0; MAX_DIM];
        for (r, i) in index.iter_mut().enumerate().take(self.ndim) {
            for (c, p) in point.iter().enumerate().take(self.ndim) {
                *i += self.inverse[r][c] * (p - self.origin[c]);
            }
            *i /= self.spacing[r];
        }
        index
    }

    /// Turns a gradient in index units into a gradient per millimetre in
    /// physical space.
    #[must_use]
    pub fn index_gradient_to_physical(&self, gradient: &Point) -> Point {
        let mut out = [0.0; MAX_DIM];
        for (c, o) in out.iter_mut().enumerate().take(self.ndim) {
            for (r, g) in gradient.iter().enumerate().take(self.ndim) {
                *o += self.inverse[r][c] * g / self.spacing[r];
            }
        }
        out
    }

    /// The physical point at the centre of the grid.
    #[must_use]
    pub fn center(&self) -> Point {
        let mut index = [0.0; MAX_DIM];
        for (i, &s) in index.iter_mut().zip(&self.size) {
            *i = (s - 1) as f64 / 2.0;
        }
        self.index_to_point(&index)
    }

    /// Whether two grids have the same size and, within a small tolerance,
    /// occupy the same physical space.
    #[must_use]
    pub fn same_grid(&self, other: &Self) -> bool {
        let tolerance = 1e-5
            * self.spacing[..self.ndim]
                .iter()
                .fold(f64::MAX, |a, &b| a.min(b));
        let close = |a: &f64, b: &f64| (a - b).abs() <= tolerance;
        self.size() == other.size()
            && self
                .spacing()
                .iter()
                .zip(other.spacing())
                .all(|(a, b)| close(a, b))
            && self
                .origin()
                .iter()
                .zip(other.origin())
                .all(|(a, b)| close(a, b))
            && self
                .direction()
                .iter()
                .zip(&other.direction())
                .all(|(a, b)| (a - b).abs() <= 1e-5)
    }
}

fn identity() -> Matrix {
    let mut m = [[0.0; MAX_DIM]; MAX_DIM];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

/// Gauss-Jordan inversion with partial pivoting.
fn invert(m: &Matrix) -> Option<Matrix> {
    let mut a = *m;
    let mut inverse = identity();
    for column in 0..MAX_DIM {
        let pivot =
            (column..MAX_DIM).max_by(|&x, &y| a[x][column].abs().total_cmp(&a[y][column].abs()))?;
        if !a[pivot][column].is_finite() || a[pivot][column].abs() < 1e-10 {
            return None;
        }
        a.swap(column, pivot);
        inverse.swap(column, pivot);
        let d = a[column][column];
        for c in 0..MAX_DIM {
            a[column][c] /= d;
            inverse[column][c] /= d;
        }
        for r in 0..MAX_DIM {
            if r != column {
                let f = a[r][column];
                for c in 0..MAX_DIM {
                    a[r][c] -= f * a[column][c];
                    inverse[r][c] -= f * inverse[column][c];
                }
            }
        }
    }
    Some(inverse)
}
