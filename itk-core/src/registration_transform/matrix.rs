//! The transforms of the form `y = M (x - c) + c + t`.

use std::ops::{Add, Mul, Neg, Sub};

use super::{ParametricTransform, SpatialJacobian, check_finite, identity_jacobian};
use crate::transform::{Affine, Transform, TransformKind};
use crate::{Error, MAX_DIM, Point, Result};

/// Which linear family a [`MatrixTransform`] is. Each names the ITK class with
/// the same parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixTransformKind {
    /// `IdentityTransform`: no parameters. 1D to 4D.
    Identity,
    /// `TranslationTransform`: `[t]`. 1D to 4D.
    Translation,
    /// `ScaleTransform`: `[s]`, about the centre. 1D to 4D.
    Scale,
    /// `ScaleLogarithmicTransform`: `[ln s]`. 1D to 4D.
    ScaleLogarithmic,
    /// `Euler2DTransform` (also `Rigid2DTransform`): `[angle, tx, ty]`.
    Euler2D,
    /// `CenteredRigid2DTransform`: `[angle, cx, cy, tx, ty]`.
    CenteredRigid2D,
    /// `Similarity2DTransform`: `[scale, angle, tx, ty]`.
    Similarity2D,
    /// `CenteredSimilarity2DTransform`: `[scale, angle, cx, cy, tx, ty]`.
    CenteredSimilarity2D,
    /// `Euler3DTransform`: `[ax, ay, az, tx, ty, tz]`, rotating `Rz Rx Ry`,
    /// or `Rz Ry Rx` after [`MatrixTransform::set_compute_zyx`].
    Euler3D,
    /// `CenteredEuler3DTransform`: `[ax, ay, az, cx, cy, cz, tx, ty, tz]`.
    CenteredEuler3D,
    /// `VersorTransform`: the vector part of a unit quaternion.
    Versor,
    /// `VersorRigid3DTransform`: `[versor, t]`.
    VersorRigid3D,
    /// `QuaternionRigidTransform`: `[qx, qy, qz, qw, t]`; the quaternion is
    /// used as given, without normalizing, as ITK does.
    QuaternionRigid,
    /// `Similarity3DTransform`: `[versor, t, scale]`.
    Similarity3D,
    /// `ScaleVersor3DTransform`: `[versor, t, s]`, where the matrix is the
    /// rotation plus `diag(s - 1)`.
    ScaleVersor3D,
    /// `ScaleSkewVersor3DTransform`: `[versor, t, s, k]`: the rotation plus
    /// `diag(s - 1)` plus the off-diagonal `k`, row by row.
    ScaleSkewVersor3D,
    /// `ComposeScaleSkewVersor3DTransform`: `[versor, t, s, k]`: rotation times
    /// `diag(s)` times the unit upper triangle `k`.
    ComposeScaleSkewVersor3D,
    /// `AffineTransform`: `[matrix row-major, t]`. 1D to 4D.
    Affine,
    /// `CenteredAffineTransform`: `[matrix row-major, c, t]`. 1D to 4D.
    CenteredAffine,
}

impl MatrixTransformKind {
    /// Every family.
    pub const ALL: [Self; 19] = [
        Self::Identity,
        Self::Translation,
        Self::Scale,
        Self::ScaleLogarithmic,
        Self::Euler2D,
        Self::CenteredRigid2D,
        Self::Similarity2D,
        Self::CenteredSimilarity2D,
        Self::Euler3D,
        Self::CenteredEuler3D,
        Self::Versor,
        Self::VersorRigid3D,
        Self::QuaternionRigid,
        Self::Similarity3D,
        Self::ScaleVersor3D,
        Self::ScaleSkewVersor3D,
        Self::ComposeScaleSkewVersor3D,
        Self::Affine,
        Self::CenteredAffine,
    ];

    /// The ITK class name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Identity => "IdentityTransform",
            Self::Translation => "TranslationTransform",
            Self::Scale => "ScaleTransform",
            Self::ScaleLogarithmic => "ScaleLogarithmicTransform",
            Self::Euler2D => "Euler2DTransform",
            Self::CenteredRigid2D => "CenteredRigid2DTransform",
            Self::Similarity2D => "Similarity2DTransform",
            Self::CenteredSimilarity2D => "CenteredSimilarity2DTransform",
            Self::Euler3D => "Euler3DTransform",
            Self::CenteredEuler3D => "CenteredEuler3DTransform",
            Self::Versor => "VersorTransform",
            Self::VersorRigid3D => "VersorRigid3DTransform",
            Self::QuaternionRigid => "QuaternionRigidTransform",
            Self::Similarity3D => "Similarity3DTransform",
            Self::ScaleVersor3D => "ScaleVersor3DTransform",
            Self::ScaleSkewVersor3D => "ScaleSkewVersor3DTransform",
            Self::ComposeScaleSkewVersor3D => "ComposeScaleSkewVersor3DTransform",
            Self::Affine => "AffineTransform",
            Self::CenteredAffine => "CenteredAffineTransform",
        }
    }

    /// The number of parameters in `ndim` dimensions, or an error if the
    /// family does not exist there.
    ///
    /// # Errors
    ///
    /// If the family is 2D or 3D only and `ndim` differs.
    pub fn number_of_parameters(self, ndim: usize) -> Result<usize> {
        let (needs, count) = match self {
            Self::Identity => (None, 0),
            Self::Translation | Self::Scale | Self::ScaleLogarithmic => (None, ndim),
            Self::Affine => (None, ndim * ndim + ndim),
            Self::CenteredAffine => (None, ndim * ndim + 2 * ndim),
            Self::Euler2D => (Some(2), 3),
            Self::CenteredRigid2D => (Some(2), 5),
            Self::Similarity2D => (Some(2), 4),
            Self::CenteredSimilarity2D => (Some(2), 6),
            Self::Euler3D | Self::VersorRigid3D => (Some(3), 6),
            Self::CenteredEuler3D => (Some(3), 9),
            Self::Versor => (Some(3), 3),
            Self::QuaternionRigid | Self::Similarity3D => (Some(3), 7),
            Self::ScaleVersor3D => (Some(3), 9),
            Self::ScaleSkewVersor3D => (Some(3), 15),
            Self::ComposeScaleSkewVersor3D => (Some(3), 12),
        };
        if ndim == 0 || ndim > MAX_DIM || needs.is_some_and(|n| n != ndim) {
            return Err(Error::unsupported(format!(
                "{} in {ndim} dimensions",
                self.name()
            )));
        }
        Ok(count)
    }

    fn composes_versor(self) -> bool {
        matches!(
            self,
            Self::VersorRigid3D
                | Self::Similarity3D
                | Self::ScaleVersor3D
                | Self::ScaleSkewVersor3D
                | Self::ComposeScaleSkewVersor3D
        )
    }
}

/// A value and its derivative with respect to one parameter.
#[derive(Clone, Copy, Debug, Default)]
struct Dual {
    v: f64,
    d: f64,
}

impl Dual {
    const ONE: Self = Self { v: 1.0, d: 0.0 };
    const TWO: Self = Self { v: 2.0, d: 0.0 };

    fn constant(v: f64) -> Self {
        Self { v, d: 0.0 }
    }

    fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.v.sin_cos();
        (
            Self {
                v: s,
                d: c * self.d,
            },
            Self {
                v: c,
                d: -s * self.d,
            },
        )
    }

    fn exp(self) -> Self {
        let e = self.v.exp();
        Self {
            v: e,
            d: e * self.d,
        }
    }

    fn sqrt(self) -> Self {
        let r = self.v.sqrt();
        Self {
            v: r,
            d: if r > 0.0 { self.d / (2.0 * r) } else { 0.0 },
        }
    }
}

impl Add for Dual {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            d: self.d + o.d,
        }
    }
}

impl Sub for Dual {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self {
            v: self.v - o.v,
            d: self.d - o.d,
        }
    }
}

impl Mul for Dual {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            d: self.d * o.v + self.v * o.d,
        }
    }
}

impl Neg for Dual {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            v: -self.v,
            d: -self.d,
        }
    }
}

type Matrix<T> = [[T; MAX_DIM]; MAX_DIM];
type Vector<T> = [T; MAX_DIM];

/// Matrix, centre, and translation.
struct Parts {
    matrix: Matrix<Dual>,
    center: Vector<Dual>,
    translation: Vector<Dual>,
}

fn product(a: &Matrix<Dual>, b: &Matrix<Dual>) -> Matrix<Dual> {
    std::array::from_fn(|r| {
        std::array::from_fn(|c| (0..MAX_DIM).fold(Dual::default(), |s, k| s + a[r][k] * b[k][c]))
    })
}

fn diagonal(values: &[Dual]) -> Matrix<Dual> {
    let mut m = [[Dual::default(); MAX_DIM]; MAX_DIM];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = values.get(i).copied().unwrap_or(Dual::ONE);
    }
    m
}

/// A rotation by `angle` that carries axis `a` towards axis `b`.
fn turn(a: usize, b: usize, angle: Dual) -> Matrix<Dual> {
    let (s, c) = angle.sin_cos();
    let mut m = diagonal(&[]);
    m[a][a] = c;
    m[b][b] = c;
    m[a][b] = -s;
    m[b][a] = s;
    m
}

fn quaternion_matrix(x: Dual, y: Dual, z: Dual, w: Dual) -> Matrix<Dual> {
    let two = Dual::TWO;
    let mut m = diagonal(&[]);
    let (xx, yy, zz, ww) = (x * x, y * y, z * z, w * w);
    m[0][0] = ww + xx - yy - zz;
    m[1][1] = ww - xx + yy - zz;
    m[2][2] = ww - xx - yy + zz;
    m[0][1] = two * (x * y - z * w);
    m[0][2] = two * (x * z + y * w);
    m[1][0] = two * (x * y + z * w);
    m[1][2] = two * (y * z - x * w);
    m[2][0] = two * (x * z - y * w);
    m[2][1] = two * (y * z + x * w);
    m
}

fn versor_matrix(v: &[Dual]) -> Matrix<Dual> {
    let (x, y, z) = (v[0], v[1], v[2]);
    let mut rest = Dual::ONE - x * x - y * y - z * z;
    if rest.v < 0.0 {
        rest = Dual::default();
    }
    quaternion_matrix(x, y, z, rest.sqrt())
}

/// Shortens a versor's vector part to at most one, as ITK does.
fn normalize_versor(v: &mut [f64]) {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm >= 1.0 - 1e-10 {
        let scale = 1.0 / (norm + norm * 1e-10);
        for x in v {
            *x *= scale;
        }
    }
}

fn parts(kind: MatrixTransformKind, ndim: usize, p: &[Dual], center: &Point, zyx: bool) -> Parts {
    use MatrixTransformKind as K;
    let mut matrix = diagonal(&[]);
    let mut center: Vector<Dual> = std::array::from_fn(|a| Dual::constant(center[a]));
    let mut translation = [Dual::default(); MAX_DIM];
    let copy = |to: &mut Vector<Dual>, from: &[Dual]| to[..from.len()].copy_from_slice(from);
    match kind {
        K::Identity => {}
        K::Translation => copy(&mut translation, p),
        K::Scale => matrix = diagonal(p),
        K::ScaleLogarithmic => {
            let s: Vec<Dual> = p.iter().map(|v| v.exp()).collect();
            matrix = diagonal(&s);
        }
        K::Euler2D => {
            matrix = turn(0, 1, p[0]);
            copy(&mut translation, &p[1..]);
        }
        K::CenteredRigid2D => {
            matrix = turn(0, 1, p[0]);
            copy(&mut center, &p[1..3]);
            copy(&mut translation, &p[3..]);
        }
        K::Similarity2D | K::CenteredSimilarity2D => {
            matrix = turn(0, 1, p[1]);
            for row in matrix.iter_mut().take(2) {
                for v in row.iter_mut().take(2) {
                    *v = *v * p[0];
                }
            }
            if kind == K::Similarity2D {
                copy(&mut translation, &p[2..]);
            } else {
                copy(&mut center, &p[2..4]);
                copy(&mut translation, &p[4..]);
            }
        }
        K::Euler3D | K::CenteredEuler3D => {
            let (x, y, z) = (turn(1, 2, p[0]), turn(2, 0, p[1]), turn(0, 1, p[2]));
            matrix = if zyx {
                product(&z, &product(&y, &x))
            } else {
                product(&z, &product(&x, &y))
            };
            if kind == K::Euler3D {
                copy(&mut translation, &p[3..]);
            } else {
                copy(&mut center, &p[3..6]);
                copy(&mut translation, &p[6..]);
            }
        }
        K::Versor => matrix = versor_matrix(p),
        K::VersorRigid3D => {
            matrix = versor_matrix(p);
            copy(&mut translation, &p[3..]);
        }
        K::QuaternionRigid => {
            matrix = quaternion_matrix(p[0], p[1], p[2], p[3]);
            copy(&mut translation, &p[4..]);
        }
        K::Similarity3D => {
            matrix = versor_matrix(p);
            for row in matrix.iter_mut().take(3) {
                for v in row.iter_mut().take(3) {
                    *v = *v * p[6];
                }
            }
            copy(&mut translation, &p[3..6]);
        }
        K::ScaleVersor3D | K::ScaleSkewVersor3D => {
            matrix = versor_matrix(p);
            for a in 0..3 {
                matrix[a][a] = matrix[a][a] + p[6 + a] - Dual::ONE;
            }
            if kind == K::ScaleSkewVersor3D {
                let places = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)];
                for (&(r, c), &k) in places.iter().zip(&p[9..]) {
                    matrix[r][c] = matrix[r][c] + k;
                }
            }
            copy(&mut translation, &p[3..6]);
        }
        K::ComposeScaleSkewVersor3D => {
            let mut skew = diagonal(&[]);
            skew[0][1] = p[9];
            skew[0][2] = p[10];
            skew[1][2] = p[11];
            matrix = product(&versor_matrix(p), &product(&diagonal(&p[6..9]), &skew));
            copy(&mut translation, &p[3..6]);
        }
        K::Affine | K::CenteredAffine => {
            for (row, values) in matrix.iter_mut().zip(p.chunks(ndim)).take(ndim) {
                row[..ndim].copy_from_slice(values);
            }
            if kind == K::Affine {
                copy(&mut translation, &p[ndim * ndim..]);
            } else {
                copy(&mut center, &p[ndim * ndim..ndim * ndim + ndim]);
                copy(&mut translation, &p[ndim * ndim + ndim..]);
            }
        }
    }
    Parts {
        matrix,
        center,
        translation,
    }
}

/// A linear transform `y = M (x - c) + c + t`, parameterized as one of ITK's
/// classes.
#[derive(Clone, Debug, PartialEq)]
pub struct MatrixTransform {
    kind: MatrixTransformKind,
    ndim: usize,
    center: Point,
    zyx: bool,
    parameters: Vec<f64>,
    /// The map itself.
    map: Affine,
    /// The derivative of the map with respect to each parameter.
    derivatives: Vec<(Matrix<f64>, Vector<f64>)>,
}

impl MatrixTransform {
    /// The identity of a family, rotating and scaling about `center`.
    ///
    /// # Errors
    ///
    /// If the family does not exist in `ndim` dimensions or the centre is not
    /// finite.
    pub fn new(kind: MatrixTransformKind, ndim: usize, center: &[f64]) -> Result<Self> {
        use MatrixTransformKind as K;
        let count = kind.number_of_parameters(ndim)?;
        let mut c = [0.0; MAX_DIM];
        if !center.is_empty() {
            if center.len() != ndim {
                return Err(Error::invalid("the centre does not match the dimension"));
            }
            check_finite(center)?;
            c[..ndim].copy_from_slice(center);
        }
        let mut parameters = vec![0.0; count];
        match kind {
            K::Scale => parameters.fill(1.0),
            K::Similarity2D | K::CenteredSimilarity2D => parameters[0] = 1.0,
            K::QuaternionRigid => parameters[3] = 1.0,
            K::Similarity3D => parameters[6] = 1.0,
            K::ScaleVersor3D | K::ScaleSkewVersor3D | K::ComposeScaleSkewVersor3D => {
                parameters[6..9].fill(1.0);
            }
            K::Affine | K::CenteredAffine => {
                for a in 0..ndim {
                    parameters[a * ndim + a] = 1.0;
                }
            }
            _ => {}
        }
        // The centred families carry their centre among the parameters.
        let first = match kind {
            K::CenteredRigid2D => Some(1),
            K::CenteredSimilarity2D => Some(2),
            K::CenteredEuler3D => Some(3),
            K::CenteredAffine => Some(ndim * ndim),
            _ => None,
        };
        if let Some(first) = first {
            parameters[first..first + ndim].copy_from_slice(&c[..ndim]);
        }
        let mut out = Self {
            kind,
            ndim,
            center: c,
            zyx: false,
            parameters,
            map: Affine::identity(ndim),
            derivatives: Vec::new(),
        };
        out.refresh()?;
        Ok(out)
    }

    /// An `AffineTransform` equal to `affine`, with the given centre.
    ///
    /// # Errors
    ///
    /// If a value is not finite.
    pub fn from_affine(affine: &Affine, center: &[f64]) -> Result<Self> {
        let n = affine.ndim;
        let mut out = Self::new(MatrixTransformKind::Affine, n, center)?;
        let mut p = Vec::with_capacity(n * n + n);
        for row in affine.matrix.iter().take(n) {
            p.extend_from_slice(&row[..n]);
        }
        let mapped = affine.apply(&out.center);
        p.extend((0..n).map(|a| mapped[a] - out.center[a]));
        out.set_parameters(&p)?;
        Ok(out)
    }

    /// The family.
    #[must_use]
    pub fn kind(&self) -> MatrixTransformKind {
        self.kind
    }

    /// The centre of rotation and scaling.
    #[must_use]
    pub fn center(&self) -> Point {
        let (_, center, _) = self.split();
        center
    }

    /// Moves the centre. For the centred families this changes parameters.
    ///
    /// # Errors
    ///
    /// If the count is wrong or a value is not finite.
    pub fn set_center(&mut self, center: &[f64]) -> Result<()> {
        use MatrixTransformKind as K;
        if center.len() != self.ndim {
            return Err(Error::invalid("the centre does not match the dimension"));
        }
        check_finite(center)?;
        self.center[..self.ndim].copy_from_slice(center);
        let n = self.ndim;
        let first = match self.kind {
            K::CenteredRigid2D => Some(1),
            K::CenteredSimilarity2D => Some(2),
            K::CenteredEuler3D => Some(3),
            K::CenteredAffine => Some(n * n),
            _ => None,
        };
        if let Some(first) = first {
            self.parameters[first..first + n].copy_from_slice(center);
        }
        self.refresh()
    }

    /// The translation `t`.
    #[must_use]
    pub fn translation(&self) -> Point {
        let (_, _, translation) = self.split();
        translation
    }

    /// The matrix, row-major.
    #[must_use]
    pub fn matrix(&self) -> Vec<f64> {
        (0..self.ndim)
            .flat_map(|r| self.map.matrix[r][..self.ndim].to_vec())
            .collect()
    }

    /// The map as `y = M x + offset`.
    #[must_use]
    pub fn affine(&self) -> Affine {
        self.map
    }

    /// The index of the first translation parameter, if the family has one.
    #[must_use]
    pub fn translation_offset(&self) -> Option<usize> {
        use MatrixTransformKind as K;
        let n = self.ndim;
        match self.kind {
            K::Translation => Some(0),
            K::Euler2D => Some(1),
            K::Similarity2D => Some(2),
            K::CenteredRigid2D | K::Euler3D | K::VersorRigid3D => Some(3),
            K::Similarity3D
            | K::ScaleVersor3D
            | K::ScaleSkewVersor3D
            | K::ComposeScaleSkewVersor3D => Some(3),
            K::CenteredSimilarity2D | K::QuaternionRigid => Some(4),
            K::CenteredEuler3D => Some(6),
            K::Affine => Some(n * n),
            K::CenteredAffine => Some(n * n + n),
            K::Identity | K::Scale | K::ScaleLogarithmic | K::Versor => None,
        }
    }

    /// For `Euler3D` families, whether rotations compose as `Rz Ry Rx`
    /// (ITK's `SetComputeZYX`).
    ///
    /// # Errors
    ///
    /// If a parameter is not finite.
    pub fn set_compute_zyx(&mut self, zyx: bool) -> Result<()> {
        self.zyx = zyx;
        self.refresh()
    }

    /// Whether rotations compose as `Rz Ry Rx`.
    #[must_use]
    pub fn compute_zyx(&self) -> bool {
        self.zyx
    }

    fn duals(&self, seed: Option<usize>) -> Parts {
        let p: Vec<Dual> = self
            .parameters
            .iter()
            .enumerate()
            .map(|(k, &v)| Dual {
                v,
                d: if seed == Some(k) { 1.0 } else { 0.0 },
            })
            .collect();
        parts(self.kind, self.ndim, &p, &self.center, self.zyx)
    }

    fn split(&self) -> (Matrix<f64>, Vector<f64>, Vector<f64>) {
        let p = self.duals(None);
        (
            p.matrix.map(|row| row.map(|v| v.v)),
            p.center.map(|v| v.v),
            p.translation.map(|v| v.v),
        )
    }

    /// Recomputes the map and its derivatives from the parameters.
    fn refresh(&mut self) -> Result<()> {
        let n = self.ndim;
        let mut map = Affine::identity(n);
        let value = self.duals(None);
        for r in 0..n {
            let mut offset = value.center[r].v + value.translation[r].v;
            for c in 0..n {
                map.matrix[r][c] = value.matrix[r][c].v;
                offset -= value.matrix[r][c].v * value.center[c].v;
            }
            map.offset[r] = offset;
        }
        check_finite(map.matrix.as_flattened())?;
        check_finite(&map.offset)?;
        self.map = map;
        self.derivatives = (0..self.parameters.len())
            .map(|k| {
                let p = self.duals(Some(k));
                let mut matrix = [[0.0; MAX_DIM]; MAX_DIM];
                let mut offset = [0.0; MAX_DIM];
                for r in 0..n {
                    let mut o = p.center[r] + p.translation[r];
                    for c in 0..n {
                        matrix[r][c] = p.matrix[r][c].d;
                        o = o - p.matrix[r][c] * p.center[c];
                    }
                    offset[r] = o.d;
                }
                (matrix, offset)
            })
            .collect();
        Ok(())
    }
}

impl From<&Transform> for MatrixTransformKind {
    fn from(transform: &Transform) -> Self {
        let n = transform.center().len();
        match transform.kind() {
            TransformKind::Translation => Self::Translation,
            TransformKind::Rigid if n == 2 => Self::Euler2D,
            TransformKind::Rigid => Self::Euler3D,
            TransformKind::Affine => Self::Affine,
        }
    }
}

impl ParametricTransform for MatrixTransform {
    fn ndim(&self) -> usize {
        self.ndim
    }

    fn parameters(&self) -> Vec<f64> {
        self.parameters.clone()
    }

    fn number_of_parameters(&self) -> usize {
        self.parameters.len()
    }

    fn set_parameters(&mut self, parameters: &[f64]) -> Result<()> {
        use MatrixTransformKind as K;
        if parameters.len() != self.parameters.len() {
            return Err(Error::invalid("wrong number of transform parameters"));
        }
        check_finite(parameters)?;
        let previous = self.parameters.clone();
        self.parameters.copy_from_slice(parameters);
        if self.kind.composes_versor() {
            normalize_versor(&mut self.parameters[..3]);
        }
        // ITK's `VersorTransform` refuses what the others shorten.
        if self.kind == K::Versor && parameters[..3].iter().map(|v| v * v).sum::<f64>() > 1.0 {
            self.parameters = previous;
            return Err(Error::invalid("a versor cannot be longer than one"));
        }
        let result = self.refresh();
        if result.is_err() {
            self.parameters = previous;
        }
        result
    }

    fn update_parameters(&mut self, update: &[f64], factor: f64) -> Result<()> {
        if update.len() != self.parameters.len() {
            return Err(Error::invalid("wrong number of transform parameters"));
        }
        let mut p: Vec<f64> = self
            .parameters
            .iter()
            .zip(update)
            .map(|(p, u)| p + factor * u)
            .collect();
        if self.kind.composes_versor() {
            // new = current * (rotation about the update by its length)
            let u = [update[0] * factor, update[1] * factor, update[2] * factor];
            let angle = u.iter().map(|v| v * v).sum::<f64>().sqrt();
            let half = angle / 2.0;
            let s = if angle > 0.0 { half.sin() / angle } else { 0.0 };
            let (bx, by, bz, bw) = (u[0] * s, u[1] * s, u[2] * s, half.cos());
            let [ax, ay, az] = [self.parameters[0], self.parameters[1], self.parameters[2]];
            let aw = (1.0 - ax * ax - ay * ay - az * az).max(0.0).sqrt();
            let mut q = [
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
            ];
            // A quaternion and its negation are one rotation; the versor is the
            // one with a scalar part that is not negative.
            if aw * bw - ax * bx - ay * by - az * bz < 0.0 {
                q = q.map(|v| -v);
            }
            p[..3].copy_from_slice(&q);
        }
        self.set_parameters(&p)
    }

    fn fixed_parameters(&self) -> Vec<f64> {
        use MatrixTransformKind as K;
        match self.kind {
            K::Identity | K::Translation => Vec::new(),
            K::Euler3D | K::CenteredEuler3D => {
                let mut p = self.center[..3].to_vec();
                p.push(f64::from(u8::from(self.zyx)));
                p
            }
            _ => self.center[..self.ndim].to_vec(),
        }
    }

    fn type_name(&self) -> String {
        let n = self.ndim;
        format!("{}_double_{n}_{n}", self.kind.name())
    }

    fn transform_point(&self, point: &Point) -> Point {
        self.map.apply(point)
    }

    fn jacobian(&self, point: &Point, out: &mut Vec<(usize, Point)>) {
        out.clear();
        let n = self.ndim;
        out.extend(
            self.derivatives
                .iter()
                .enumerate()
                .map(|(k, (matrix, offset))| {
                    let mut column = [0.0; MAX_DIM];
                    for r in 0..n {
                        column[r] = offset[r];
                        for c in 0..n {
                            column[r] += matrix[r][c] * point[c];
                        }
                    }
                    (k, column)
                }),
        );
    }

    fn spatial_jacobian(&self, _point: &Point) -> SpatialJacobian {
        let mut m = identity_jacobian();
        for (r, row) in m.iter_mut().enumerate().take(self.ndim) {
            row[..self.ndim].copy_from_slice(&self.map.matrix[r][..self.ndim]);
        }
        m
    }

    fn as_affine(&self) -> Option<Affine> {
        Some(self.map)
    }

    fn boxed_clone(&self) -> Box<dyn ParametricTransform> {
        Box::new(self.clone())
    }
}
