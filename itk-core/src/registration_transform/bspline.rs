//! ITK's `BSplineTransform` of cubic order.

// Indices run over several fixed-size arrays at once.
#![allow(clippy::needless_range_loop)]

use super::{
    ParametricTransform, SpatialJacobian, check_finite, grid_from_fixed, grid_to_fixed,
    identity_jacobian,
};
use crate::{Error, Geometry, MAX_DIM, Point, Result};

/// The most control points a grid may have.
const GRID_LIMIT: usize = 1 << 24;

/// A cubic B-spline deformation, `y = x + Σ w(x) c`, on a control grid laid
/// over a domain, as ITK's `BSplineTransform`.
///
/// The parameters are the control point displacements: all first components,
/// then all second components, and so on. Outside the domain a point maps to
/// itself. ITK's initial transform (an arbitrary bulk transform added to the
/// deformation, `BSplineDeformableTransform`) is a [`super::CompositeTransform`]
/// here.
#[derive(Clone, Debug, PartialEq)]
pub struct BSplineTransform {
    /// The control grid.
    grid: Geometry,
    coefficients: Vec<f64>,
}

/// The control points that influence one point.
struct Support {
    /// The first grid index along each axis.
    start: [usize; MAX_DIM],
    weights: [[f64; 4]; MAX_DIM],
    slopes: [[f64; 4]; MAX_DIM],
}

impl BSplineTransform {
    /// A transform over a domain that starts at `origin`, extends
    /// `physical_dimensions` millimetres along the axes of `direction`
    /// (row-major; empty for the identity), and is divided into `mesh_size`
    /// cells. All coefficients are zero.
    ///
    /// # Errors
    ///
    /// If a length is wrong, a dimension is not positive, or the grid is too
    /// large.
    pub fn new(
        origin: &[f64],
        physical_dimensions: &[f64],
        mesh_size: &[usize],
        direction: &[f64],
    ) -> Result<Self> {
        let n = origin.len();
        if n == 0 || n > MAX_DIM || physical_dimensions.len() != n || mesh_size.len() != n {
            return Err(Error::invalid(
                "B-spline domain arguments differ in dimension",
            ));
        }
        let identity: Vec<f64> = (0..n * n)
            .map(|k| f64::from(u8::from(k % (n + 1) == 0)))
            .collect();
        let direction = if direction.is_empty() {
            &identity[..]
        } else {
            direction
        };
        if direction.len() != n * n || mesh_size.contains(&0) {
            return Err(Error::invalid("B-spline domain is not usable"));
        }
        let size = mesh_size
            .iter()
            .map(|&m| m.checked_add(3))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::invalid("B-spline mesh is too large"))?;
        let spacing: Vec<f64> = physical_dimensions
            .iter()
            .zip(mesh_size)
            .map(|(&d, &m)| d / m as f64)
            .collect();
        // The grid starts one cell before the domain.
        let grid_origin: Vec<f64> = (0..n)
            .map(|r| {
                origin[r]
                    - (0..n)
                        .map(|c| direction[r * n + c] * spacing[c])
                        .sum::<f64>()
            })
            .collect();
        let grid = Geometry::new(&size)?
            .with_spacing(&spacing)?
            .with_origin(&grid_origin)?
            .with_direction(direction)?;
        Self::on_grid(grid)
    }

    fn on_grid(grid: Geometry) -> Result<Self> {
        let count = Some(grid.len())
            .filter(|&n| n <= GRID_LIMIT)
            .and_then(|n| n.checked_mul(grid.ndim()))
            .ok_or_else(|| Error::invalid("B-spline grid is too large"))?;
        Ok(Self {
            grid,
            coefficients: vec![0.0; count],
        })
    }

    /// A transform from ITK's fixed parameters (grid size, origin, spacing,
    /// direction) and parameters.
    ///
    /// # Errors
    ///
    /// If the fixed parameters do not describe a grid of the parameters' size.
    pub fn from_itk(ndim: usize, fixed: &[f64], parameters: &[f64]) -> Result<Self> {
        let grid = grid_from_fixed(ndim, fixed)?;
        if grid.size().iter().any(|&s| s < 4) {
            return Err(Error::invalid("a cubic B-spline grid needs four points"));
        }
        if grid.len().checked_mul(ndim) != Some(parameters.len()) {
            return Err(Error::invalid(
                "B-spline coefficients do not match its grid",
            ));
        }
        let mut out = Self::on_grid(grid)?;
        out.set_parameters(parameters)?;
        Ok(out)
    }

    /// The control grid: its size is the mesh size plus three.
    #[must_use]
    pub fn grid(&self) -> &Geometry {
        &self.grid
    }

    /// The cells of the domain along each axis.
    #[must_use]
    pub fn mesh_size(&self) -> Vec<usize> {
        self.grid.size().iter().map(|&s| s - 3).collect()
    }

    fn support(&self, point: &Point) -> Option<Support> {
        let index = self.grid.point_to_index(point);
        let mut s = Support {
            start: [0; MAX_DIM],
            weights: [[1.0, 0.0, 0.0, 0.0]; MAX_DIM],
            slopes: [[0.0; 4]; MAX_DIM],
        };
        for a in 0..self.grid.ndim() {
            let size = self.grid.size()[a];
            let x = index[a];
            let last = (size - 2) as f64;
            if !(x >= 1.0 && x <= last) {
                return None;
            }
            let cell = (x.floor() as usize).min(size - 3);
            let t = x - cell as f64;
            s.start[a] = cell - 1;
            let u = 1.0 - t;
            s.weights[a] = [
                u * u * u / 6.0,
                (4.0 - 6.0 * t * t + 3.0 * t * t * t) / 6.0,
                (4.0 - 6.0 * u * u + 3.0 * u * u * u) / 6.0,
                t * t * t / 6.0,
            ];
            s.slopes[a] = [
                -0.5 * u * u,
                -2.0 * t + 1.5 * t * t,
                2.0 * u - 1.5 * u * u,
                0.5 * t * t,
            ];
        }
        Some(s)
    }

    /// Calls `f(grid offset, weight, k)` for each supporting control point,
    /// where `k` is its position within the support along each axis.
    fn visit(&self, s: &Support, mut f: impl FnMut(usize, f64, [usize; MAX_DIM])) {
        let ndim = self.grid.ndim();
        let strides = self.grid.strides();
        for n in 0..1usize << (2 * ndim) {
            let mut offset = 0;
            let mut weight = 1.0;
            let mut k = [0; MAX_DIM];
            for a in 0..ndim {
                k[a] = n >> (2 * a) & 3;
                offset += (s.start[a] + k[a]) * strides[a];
                weight *= s.weights[a][k[a]];
            }
            f(offset, weight, k);
        }
    }
}

impl ParametricTransform for BSplineTransform {
    fn ndim(&self) -> usize {
        self.grid.ndim()
    }

    fn parameters(&self) -> Vec<f64> {
        self.coefficients.clone()
    }

    fn number_of_parameters(&self) -> usize {
        self.coefficients.len()
    }

    fn set_parameters(&mut self, parameters: &[f64]) -> Result<()> {
        if parameters.len() != self.coefficients.len() {
            return Err(Error::invalid("wrong number of transform parameters"));
        }
        check_finite(parameters)?;
        self.coefficients.copy_from_slice(parameters);
        Ok(())
    }

    fn fixed_parameters(&self) -> Vec<f64> {
        grid_to_fixed(&self.grid)
    }

    fn type_name(&self) -> String {
        let n = self.ndim();
        format!("BSplineTransform_double_{n}_{n}")
    }

    fn transform_point(&self, point: &Point) -> Point {
        let mut out = *point;
        if let Some(s) = self.support(point) {
            let len = self.grid.len();
            self.visit(&s, |offset, weight, _| {
                for (d, o) in out.iter_mut().enumerate().take(self.grid.ndim()) {
                    *o += weight * self.coefficients[d * len + offset];
                }
            });
        }
        out
    }

    fn jacobian(&self, point: &Point, out: &mut Vec<(usize, Point)>) {
        out.clear();
        if let Some(s) = self.support(point) {
            let len = self.grid.len();
            self.visit(&s, |offset, weight, _| {
                for d in 0..self.grid.ndim() {
                    let mut column = [0.0; MAX_DIM];
                    column[d] = weight;
                    out.push((d * len + offset, column));
                }
            });
        }
    }

    fn spatial_jacobian(&self, point: &Point) -> SpatialJacobian {
        let mut out = identity_jacobian();
        let Some(s) = self.support(point) else {
            return out;
        };
        let ndim = self.grid.ndim();
        let len = self.grid.len();
        // The derivative of the continuous index with respect to the point.
        let mut inverse = [[0.0; MAX_DIM]; MAX_DIM];
        for (r, row) in inverse.iter_mut().enumerate().take(ndim) {
            let mut unit = [0.0; MAX_DIM];
            unit[r] = 1.0;
            *row = self.grid.index_gradient_to_physical(&unit);
        }
        self.visit(&s, |offset, _, k| {
            for axis in 0..ndim {
                let slope: f64 = (0..ndim)
                    .map(|a| {
                        if a == axis {
                            s.slopes[a][k[a]]
                        } else {
                            s.weights[a][k[a]]
                        }
                    })
                    .product();
                for (d, row) in out.iter_mut().enumerate().take(ndim) {
                    let c = self.coefficients[d * len + offset];
                    for (v, j) in row.iter_mut().zip(inverse[axis]).take(ndim) {
                        *v += c * slope * j;
                    }
                }
            }
        });
        out
    }

    fn boxed_clone(&self) -> Box<dyn ParametricTransform> {
        Box::new(self.clone())
    }
}
