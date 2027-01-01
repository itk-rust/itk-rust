//! Linear spatial transforms.
//!
//! As in ITK, a transform used for resampling maps a point of the output (fixed)
//! space to a point of the input (moving) space.

use crate::{Error, MAX_DIM, Point, Result};

/// An affine map `y = matrix * x + offset`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine {
    /// The number of dimensions.
    pub ndim: usize,
    /// The linear part, `matrix[row][column]`.
    pub matrix: [[f64; MAX_DIM]; MAX_DIM],
    /// The constant part.
    pub offset: Point,
}

impl Affine {
    /// The map that leaves points where they are.
    #[must_use]
    pub fn identity(ndim: usize) -> Self {
        let mut matrix = [[0.0; MAX_DIM]; MAX_DIM];
        for (i, row) in matrix.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        Self {
            ndim,
            matrix,
            offset: [0.0; MAX_DIM],
        }
    }

    /// `y = matrix * (x - center) + center + translation`, the ITK form, from a
    /// row-major matrix.
    ///
    /// # Errors
    ///
    /// If the slices do not match the dimension, or a value is not finite.
    pub fn centered(matrix: &[f64], translation: &[f64], center: &[f64]) -> Result<Self> {
        let n = translation.len();
        if n == 0 || n > MAX_DIM || center.len() != n || matrix.len() != n * n {
            return Err(Error::invalid(
                "transform parameters do not match its dimension",
            ));
        }
        if !matrix
            .iter()
            .chain(translation)
            .chain(center)
            .all(|v| v.is_finite())
        {
            return Err(Error::invalid("transform parameters are not finite"));
        }
        let mut out = Self::identity(n);
        for (r, row) in matrix.chunks_exact(n).enumerate() {
            out.matrix[r][..n].copy_from_slice(row);
            let rotated: f64 = row.iter().zip(center).map(|(m, c)| m * c).sum();
            out.offset[r] = center[r] + translation[r] - rotated;
        }
        Ok(out)
    }

    /// Maps a point.
    #[must_use]
    pub fn apply(&self, point: &Point) -> Point {
        let mut out = [0.0; MAX_DIM];
        for (r, o) in out.iter_mut().enumerate().take(self.ndim) {
            *o = self.offset[r];
            for (c, p) in point.iter().enumerate().take(self.ndim) {
                *o += self.matrix[r][c] * p;
            }
        }
        out
    }
}

/// The family of transform to optimize.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransformKind {
    /// Translation only.
    Translation,
    /// Rotation and translation; 2D or 3D.
    Rigid,
    /// Any linear map and translation.
    Affine,
}

/// A transform with its parameters, rotating about a fixed centre.
///
/// Parameters, as ordered by ITK: translation `[t...]`; rigid 2D
/// `[angle, tx, ty]`; rigid 3D `[angle_x, angle_y, angle_z, tx, ty, tz]`
/// composed as `Rz * Rx * Ry`; affine `[matrix row-major..., t...]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Transform {
    kind: TransformKind,
    ndim: usize,
    center: Point,
    parameters: Vec<f64>,
}

impl Transform {
    /// The identity transform of a family.
    ///
    /// # Errors
    ///
    /// If the dimension is unusable, or a rigid transform is not 2D or 3D.
    pub fn new(kind: TransformKind, ndim: usize, center: Point) -> Result<Self> {
        if ndim == 0 || ndim > MAX_DIM {
            return Err(Error::invalid(format!("transform dimension {ndim}")));
        }
        let parameters = match kind {
            TransformKind::Translation => vec![0.0; ndim],
            TransformKind::Rigid => match ndim {
                2 => vec![0.0; 3],
                3 => vec![0.0; 6],
                _ => return Err(Error::unsupported("rigid transforms are 2D or 3D")),
            },
            TransformKind::Affine => {
                let mut p = vec![0.0; ndim * ndim + ndim];
                for i in 0..ndim {
                    p[i * ndim + i] = 1.0;
                }
                p
            }
        };
        Ok(Self {
            kind,
            ndim,
            center,
            parameters,
        })
    }

    /// The transform family.
    #[must_use]
    pub fn kind(&self) -> TransformKind {
        self.kind
    }

    /// The parameters.
    #[must_use]
    pub fn parameters(&self) -> &[f64] {
        &self.parameters
    }

    /// The centre of rotation.
    #[must_use]
    pub fn center(&self) -> &[f64] {
        &self.center[..self.ndim]
    }

    /// Replaces the parameters.
    ///
    /// # Errors
    ///
    /// If the count is wrong.
    pub fn set_parameters(&mut self, parameters: &[f64]) -> Result<()> {
        if parameters.len() != self.parameters.len() {
            return Err(Error::invalid("wrong number of transform parameters"));
        }
        self.parameters.copy_from_slice(parameters);
        Ok(())
    }

    /// The index of the first translation parameter.
    #[must_use]
    pub fn translation_offset(&self) -> usize {
        self.parameters.len() - self.ndim
    }

    /// The matrix, row-major, without the translation.
    #[must_use]
    pub fn matrix(&self) -> Vec<f64> {
        let n = self.ndim;
        let p = &self.parameters;
        match (self.kind, n) {
            (TransformKind::Translation, _) => {
                let identity = Affine::identity(n);
                (0..n)
                    .flat_map(|r| identity.matrix[r][..n].to_vec())
                    .collect()
            }
            (TransformKind::Rigid, 2) => {
                let (s, c) = p[0].sin_cos();
                vec![c, -s, s, c]
            }
            (TransformKind::Rigid, _) => {
                let (sx, cx) = p[0].sin_cos();
                let (sy, cy) = p[1].sin_cos();
                let (sz, cz) = p[2].sin_cos();
                vec![
                    cz * cy - sz * sx * sy,
                    -sz * cx,
                    cz * sy + sz * sx * cy,
                    sz * cy + cz * sx * sy,
                    cz * cx,
                    sz * sy - cz * sx * cy,
                    -cx * sy,
                    sx,
                    cx * cy,
                ]
            }
            (TransformKind::Affine, _) => p[..n * n].to_vec(),
        }
    }

    /// The transform as an affine map.
    ///
    /// # Errors
    ///
    /// If a parameter is not finite.
    pub fn to_affine(&self) -> Result<Affine> {
        Affine::centered(
            &self.matrix(),
            &self.parameters[self.translation_offset()..],
            self.center(),
        )
    }
}
