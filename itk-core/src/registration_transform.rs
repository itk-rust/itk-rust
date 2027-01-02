//! Parameterized spatial transforms, as ITK's `Transform` hierarchy.
//!
//! As everywhere in ITK, a transform used for resampling or registration maps
//! a point of the fixed (output) space to a point of the moving (input) space.
//! Parameters and fixed parameters are ordered as ITK orders them, so a
//! transform can be exchanged with ITK through its text files.
//!
//! - [`MatrixTransform`]: the linear families (translation, Euler, versor,
//!   similarity, scale, affine, and their centred forms).
//! - [`BSplineTransform`]: a cubic B-spline deformation on a control grid.
//! - [`DisplacementFieldTransform`]: a dense displacement field.
//! - [`CompositeTransform`]: a chain of transforms.
//!
//! The types in [`crate::transform`] remain for plain affine maps.

use std::fmt;

use crate::registration_field::DisplacementField;
use crate::transform::Affine;
use crate::{Error, Geometry, MAX_DIM, Point, Result};

mod bspline;
mod matrix;

pub use bspline::BSplineTransform;
pub use matrix::{MatrixTransform, MatrixTransformKind};

/// `matrix[row][column]` of a spatial derivative.
pub type SpatialJacobian = [[f64; MAX_DIM]; MAX_DIM];

/// A transform with parameters that an optimizer can change.
pub trait ParametricTransform: fmt::Debug + Send + Sync {
    /// The number of dimensions of the points mapped.
    fn ndim(&self) -> usize;

    /// The optimizable parameters, ordered as ITK's `GetParameters`.
    fn parameters(&self) -> Vec<f64>;

    /// The number of parameters.
    fn number_of_parameters(&self) -> usize;

    /// Replaces the parameters.
    ///
    /// # Errors
    ///
    /// If the count is wrong or a value is not finite.
    fn set_parameters(&mut self, parameters: &[f64]) -> Result<()>;

    /// The parameters that are not optimized, such as a centre of rotation,
    /// ordered as ITK's `GetFixedParameters`.
    fn fixed_parameters(&self) -> Vec<f64>;

    /// ITK's class name in a transform file, such as
    /// `Euler3DTransform_double_3_3`.
    fn type_name(&self) -> String;

    /// Maps a point.
    fn transform_point(&self, point: &Point) -> Point;

    /// The derivative of [`ParametricTransform::transform_point`] with respect
    /// to the parameters, as ITK's `ComputeJacobianWithRespectToParameters`.
    /// Replaces `out` with a column for every parameter whose derivative at this
    /// point is not identically zero.
    fn jacobian(&self, point: &Point, out: &mut Vec<(usize, Point)>);

    /// The derivative of the mapped point with respect to the input point.
    fn spatial_jacobian(&self, point: &Point) -> SpatialJacobian;

    /// Adds `factor * update` to the parameters, as ITK's
    /// `UpdateTransformParameters`. Versor rigid, similarity, and scale-versor
    /// transforms compose the rotation instead of adding it.
    ///
    /// # Errors
    ///
    /// As [`ParametricTransform::set_parameters`].
    fn update_parameters(&mut self, update: &[f64], factor: f64) -> Result<()> {
        let mut p = self.parameters();
        if update.len() != p.len() {
            return Err(Error::invalid("wrong number of transform parameters"));
        }
        for (p, u) in p.iter_mut().zip(update) {
            *p += factor * u;
        }
        self.set_parameters(&p)
    }

    /// Whether each parameter affects only a neighbourhood, as for a
    /// displacement field.
    fn has_local_support(&self) -> bool {
        false
    }

    /// The equivalent affine map of a linear transform.
    fn as_affine(&self) -> Option<Affine> {
        None
    }

    /// The transforms a composite is made of, in the order added.
    fn members(&self) -> Option<&[Box<dyn ParametricTransform>]> {
        None
    }

    /// A boxed copy.
    fn boxed_clone(&self) -> Box<dyn ParametricTransform>;
}

impl Clone for Box<dyn ParametricTransform> {
    fn clone(&self) -> Self {
        self.boxed_clone()
    }
}

fn check_finite(parameters: &[f64]) -> Result<()> {
    if parameters.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::invalid("transform parameters are not finite"))
    }
}

fn identity_jacobian() -> SpatialJacobian {
    let mut m = [[0.0; MAX_DIM]; MAX_DIM];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

/// ITK's `DisplacementFieldTransform`: `y = x + u(x)`, with `u` interpolated
/// linearly from a field and zero outside it.
///
/// Its parameters are the displacements, the components of each pixel
/// adjacent, as in ITK.
#[derive(Clone, Debug, PartialEq)]
pub struct DisplacementFieldTransform {
    field: DisplacementField,
}

impl DisplacementFieldTransform {
    /// A transform over a field.
    ///
    /// # Errors
    ///
    /// If a displacement is not finite.
    pub fn new(field: DisplacementField) -> Result<Self> {
        for c in field.components() {
            check_finite(c)?;
        }
        Ok(Self { field })
    }

    /// The field.
    #[must_use]
    pub fn field(&self) -> &DisplacementField {
        &self.field
    }

    /// Takes the field.
    #[must_use]
    pub fn into_field(self) -> DisplacementField {
        self.field
    }

    /// A transform from ITK's fixed parameters (size, origin, spacing,
    /// direction) and parameters.
    ///
    /// # Errors
    ///
    /// If the fixed parameters do not describe a grid of the parameters' size.
    pub fn from_itk(ndim: usize, fixed: &[f64], parameters: &[f64]) -> Result<Self> {
        let geometry = grid_from_fixed(ndim, fixed)?;
        if geometry.len().checked_mul(ndim) != Some(parameters.len()) {
            return Err(Error::invalid(
                "displacement field parameters do not match its grid",
            ));
        }
        let components = (0..ndim)
            .map(|d| parameters.iter().skip(d).step_by(ndim).copied().collect())
            .collect();
        Self::new(DisplacementField::new(geometry, components)?)
    }
}

/// A grid from ITK's `[size, origin, spacing, direction]` fixed parameters.
fn grid_from_fixed(ndim: usize, fixed: &[f64]) -> Result<Geometry> {
    if ndim == 0 || ndim > MAX_DIM || fixed.len() != ndim * (3 + ndim) {
        return Err(Error::invalid(
            "a grid needs its size, origin, spacing, and direction",
        ));
    }
    let size = fixed[..ndim]
        .iter()
        .map(|&v| {
            if v >= 1.0 && v <= f64::from(u32::MAX) && v.fract() == 0.0 {
                Ok(v as usize)
            } else {
                Err(Error::invalid(format!("grid size {v}")))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Geometry::new(&size)?
        .with_origin(&fixed[ndim..2 * ndim])?
        .with_spacing(&fixed[2 * ndim..3 * ndim])?
        .with_direction(&fixed[3 * ndim..])
}

fn grid_to_fixed(g: &Geometry) -> Vec<f64> {
    let mut out: Vec<f64> = g.size().iter().map(|&s| s as f64).collect();
    out.extend_from_slice(g.origin());
    out.extend_from_slice(g.spacing());
    out.extend(g.direction());
    out
}

impl ParametricTransform for DisplacementFieldTransform {
    fn ndim(&self) -> usize {
        self.field.ndim()
    }

    fn parameters(&self) -> Vec<f64> {
        let n = self.ndim();
        let len = self.field.geometry().len();
        (0..len * n)
            .map(|k| self.field.components()[k % n][k / n])
            .collect()
    }

    fn number_of_parameters(&self) -> usize {
        self.field.geometry().len() * self.ndim()
    }

    fn set_parameters(&mut self, parameters: &[f64]) -> Result<()> {
        if parameters.len() != self.number_of_parameters() {
            return Err(Error::invalid("wrong number of transform parameters"));
        }
        check_finite(parameters)?;
        let n = self.ndim();
        for (d, component) in self.field.components_mut().enumerate() {
            for (v, p) in component
                .iter_mut()
                .zip(parameters.iter().skip(d).step_by(n))
            {
                *v = *p;
            }
        }
        Ok(())
    }

    fn fixed_parameters(&self) -> Vec<f64> {
        grid_to_fixed(self.field.geometry())
    }

    fn type_name(&self) -> String {
        let n = self.ndim();
        format!("DisplacementFieldTransform_double_{n}_{n}")
    }

    fn transform_point(&self, point: &Point) -> Point {
        let u = self.field.displacement_at(point);
        std::array::from_fn(|a| point[a] + u[a])
    }

    /// The identity on the pixel nearest the point: a field has local support.
    fn jacobian(&self, point: &Point, out: &mut Vec<(usize, Point)>) {
        out.clear();
        let g = self.field.geometry();
        let index = g.point_to_index(point);
        let n = self.ndim();
        let mut offset = 0;
        let strides = g.strides();
        for a in 0..n {
            let i = (index[a] + 0.5).floor();
            if !(i >= 0.0 && i < g.size()[a] as f64) {
                return;
            }
            offset += i as usize * strides[a];
        }
        for d in 0..n {
            let mut column = [0.0; MAX_DIM];
            column[d] = 1.0;
            out.push((offset * n + d, column));
        }
    }

    /// By central differences over one pixel of the field.
    fn spatial_jacobian(&self, point: &Point) -> SpatialJacobian {
        let mut m = identity_jacobian();
        let g = self.field.geometry();
        let n = self.ndim();
        for c in 0..n {
            let h = g.spacing().iter().copied().fold(f64::MAX, f64::min) * 0.5;
            let (mut low, mut high) = (*point, *point);
            low[c] -= h;
            high[c] += h;
            let (a, b) = (
                self.field.displacement_at(&low),
                self.field.displacement_at(&high),
            );
            for r in 0..n {
                m[r][c] += (b[r] - a[r]) / (2.0 * h);
            }
        }
        m
    }

    fn has_local_support(&self) -> bool {
        true
    }

    fn boxed_clone(&self) -> Box<dyn ParametricTransform> {
        Box::new(self.clone())
    }
}

/// ITK's `CompositeTransform`: a queue of transforms applied from the last one
/// added to the first, so `[a, b]` maps `x` to `a(b(x))`.
///
/// All transforms are optimized; their parameters are concatenated from the
/// last to the first, as ITK does. ITK can also mark some as fixed.
#[derive(Clone, Debug)]
pub struct CompositeTransform {
    ndim: usize,
    transforms: Vec<Box<dyn ParametricTransform>>,
}

impl CompositeTransform {
    /// An empty composite, which maps points to themselves.
    ///
    /// # Errors
    ///
    /// If the dimension is unusable.
    pub fn new(ndim: usize) -> Result<Self> {
        if ndim == 0 || ndim > MAX_DIM {
            return Err(Error::invalid(format!("transform dimension {ndim}")));
        }
        Ok(Self {
            ndim,
            transforms: Vec::new(),
        })
    }

    /// Adds a transform, which is applied before those already present, as
    /// ITK's `AddTransform`.
    ///
    /// # Errors
    ///
    /// If its dimension differs.
    pub fn add_transform(&mut self, transform: Box<dyn ParametricTransform>) -> Result<()> {
        if transform.ndim() != self.ndim {
            return Err(Error::invalid(
                "a composite transform's members must have one dimension",
            ));
        }
        self.transforms.push(transform);
        Ok(())
    }

    /// The members in the order added.
    #[must_use]
    pub fn transforms(&self) -> &[Box<dyn ParametricTransform>] {
        &self.transforms
    }
}

impl ParametricTransform for CompositeTransform {
    fn ndim(&self) -> usize {
        self.ndim
    }

    fn parameters(&self) -> Vec<f64> {
        self.transforms
            .iter()
            .rev()
            .flat_map(|t| t.parameters())
            .collect()
    }

    fn number_of_parameters(&self) -> usize {
        self.transforms
            .iter()
            .map(|t| t.number_of_parameters())
            .sum()
    }

    fn set_parameters(&mut self, parameters: &[f64]) -> Result<()> {
        if parameters.len() != self.number_of_parameters() {
            return Err(Error::invalid("wrong number of transform parameters"));
        }
        check_finite(parameters)?;
        let mut rest = parameters;
        for t in self.transforms.iter_mut().rev() {
            let (own, next) = rest.split_at(t.number_of_parameters());
            t.set_parameters(own)?;
            rest = next;
        }
        Ok(())
    }

    fn update_parameters(&mut self, update: &[f64], factor: f64) -> Result<()> {
        if update.len() != self.number_of_parameters() {
            return Err(Error::invalid("wrong number of transform parameters"));
        }
        let mut rest = update;
        for t in self.transforms.iter_mut().rev() {
            let (own, next) = rest.split_at(t.number_of_parameters());
            t.update_parameters(own, factor)?;
            rest = next;
        }
        Ok(())
    }

    fn fixed_parameters(&self) -> Vec<f64> {
        self.transforms
            .iter()
            .rev()
            .flat_map(|t| t.fixed_parameters())
            .collect()
    }

    fn type_name(&self) -> String {
        let n = self.ndim;
        format!("CompositeTransform_double_{n}_{n}")
    }

    fn members(&self) -> Option<&[Box<dyn ParametricTransform>]> {
        Some(&self.transforms)
    }

    fn transform_point(&self, point: &Point) -> Point {
        self.transforms
            .iter()
            .rev()
            .fold(*point, |p, t| t.transform_point(&p))
    }

    fn jacobian(&self, point: &Point, out: &mut Vec<(usize, Point)>) {
        out.clear();
        let mut column = Vec::new();
        let mut at = *point;
        let mut first = 0;
        for t in self.transforms.iter().rev() {
            // Carry earlier columns through this transform.
            let outer = t.spatial_jacobian(&at);
            for (_, v) in out.iter_mut() {
                *v = product(&outer, v, self.ndim);
            }
            t.jacobian(&at, &mut column);
            out.extend(column.iter().map(|&(j, v)| (first + j, v)));
            first += t.number_of_parameters();
            at = t.transform_point(&at);
        }
    }

    fn spatial_jacobian(&self, point: &Point) -> SpatialJacobian {
        let mut m = identity_jacobian();
        let mut at = *point;
        for t in self.transforms.iter().rev() {
            let outer = t.spatial_jacobian(&at);
            let mut next = identity_jacobian();
            for r in 0..self.ndim {
                for c in 0..self.ndim {
                    next[r][c] = (0..self.ndim).map(|k| outer[r][k] * m[k][c]).sum();
                }
            }
            m = next;
            at = t.transform_point(&at);
        }
        m
    }

    fn has_local_support(&self) -> bool {
        self.transforms.iter().any(|t| t.has_local_support())
    }

    fn as_affine(&self) -> Option<Affine> {
        let mut out = Affine::identity(self.ndim);
        for t in self.transforms.iter().rev() {
            let outer = t.as_affine()?;
            let mut next = Affine::identity(self.ndim);
            for r in 0..self.ndim {
                for c in 0..self.ndim {
                    next.matrix[r][c] = (0..self.ndim)
                        .map(|k| outer.matrix[r][k] * out.matrix[k][c])
                        .sum();
                }
            }
            next.offset = outer.apply(&out.offset);
            out = next;
        }
        Some(out)
    }

    fn boxed_clone(&self) -> Box<dyn ParametricTransform> {
        Box::new(self.clone())
    }
}

fn product(m: &SpatialJacobian, v: &Point, ndim: usize) -> Point {
    let mut out = [0.0; MAX_DIM];
    for (r, o) in out.iter_mut().enumerate().take(ndim) {
        *o = (0..ndim).map(|c| m[r][c] * v[c]).sum();
    }
    out
}
