//! ITK transform files, as ITK's `TransformFileReader` and
//! `TransformFileWriter`: the text format (`.tfm`, `.txt`; `TxtTransformIO`) and
//! the MATLAB level 4 format (`.mat`; `MatlabTransformIO`). The HDF5 format is
//! not handled.
//!
//! A [`TransformRecord`] holds what a file holds: a type name and parameters.
//! Linear transforms turn into an [`Affine`]; others, such as B-splines, are
//! read and written but not evaluated.
//!
//! [`crate::transform_file`] reads a single linear transform of the commonest
//! classes as an affine, and writes an affine.
//!
//! ```no_run
//! use itk_io::formats::transforms;
//!
//! let records = transforms::read("rigid.tfm")?;
//! let affine = transforms::to_affine(&records)?;
//! # Ok::<(), itk_core::Error>(())
//! ```

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use itk_core::transform::Affine;
use itk_core::{Error, MAX_DIM, Result};

use crate::{naming, raw};

/// The largest transform file accepted.
const LIMIT: u64 = 64 << 20;
/// The longest name in a MATLAB file.
const NAME_LIMIT: usize = 256;
const MAGIC: &str = "#Insight Transform File";
const COMPOSITE: &str = "CompositeTransform";

/// One transform of a file.
#[derive(Clone, Debug, PartialEq)]
pub struct TransformRecord {
    /// ITK's type string, such as `Euler3DTransform_double_3_3`: the class,
    /// the parameter type, and the input and output dimensions.
    pub name: String,
    /// The optimizable parameters, ITK's `Parameters`.
    pub parameters: Vec<f64>,
    /// ITK's `FixedParameters`, such as a centre of rotation.
    pub fixed_parameters: Vec<f64>,
}

/// How file formats are told apart.
enum Kind {
    Text,
    Matlab,
}

fn kind(path: &Path) -> Result<Kind> {
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    match extension.as_deref() {
        Some("tfm" | "txt") => Ok(Kind::Text),
        Some("mat") => Ok(Kind::Matlab),
        _ => Err(Error::unsupported(format!(
            "transform file {}; use .tfm, .txt, or .mat",
            path.display()
        ))),
    }
}

impl TransformRecord {
    /// A record from its parts.
    #[must_use]
    pub fn new(name: impl Into<String>, parameters: Vec<f64>, fixed_parameters: Vec<f64>) -> Self {
        Self {
            name: name.into(),
            parameters,
            fixed_parameters,
        }
    }

    /// An ITK `AffineTransform` with a zero centre holding this map.
    #[must_use]
    pub fn from_affine(affine: &Affine) -> Self {
        let n = affine.ndim;
        let parameters = (0..n)
            .flat_map(|r| affine.matrix[r][..n].to_vec())
            .chain(affine.offset[..n].iter().copied())
            .collect();
        Self::new(
            format!("AffineTransform_double_{n}_{n}"),
            parameters,
            vec![0.0; n],
        )
    }

    /// The class, such as `Euler3DTransform`.
    #[must_use]
    pub fn class_name(&self) -> &str {
        self.name.split('_').next().unwrap_or_default()
    }

    /// Whether the parameters are single precision.
    fn single(&self) -> bool {
        self.name.split('_').nth(1) == Some("float")
    }

    /// The input and output dimensions the name gives.
    #[must_use]
    pub fn dimensions(&self) -> Option<(usize, usize)> {
        let mut parts = self.name.split('_').skip(2);
        Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
    }

    /// This transform as an affine map, `y = matrix * x + offset`.
    ///
    /// Handled classes: affine (`AffineTransform`, `MatrixOffsetTransformBase`,
    /// `CenteredAffineTransform`, `FixedCenterOfRotationAffineTransform`,
    /// `ScalableAffineTransform`), `IdentityTransform`,
    /// `TranslationTransform`, `ScaleTransform`, `ScaleLogarithmicTransform`,
    /// the 2D rigid and similarity transforms, and the 3D Euler, versor,
    /// quaternion, and similarity transforms.
    ///
    /// A versor longer than one, beyond rounding, is refused, as
    /// [`crate::transform_file`] does; ITK shortens it.
    ///
    /// # Errors
    ///
    /// If the class is not linear or not known, or the parameters do not fit it.
    pub fn to_affine(&self) -> Result<Affine> {
        let (n, out) = self
            .dimensions()
            .ok_or_else(|| Error::format(format!("transform type {:?}", self.name)))?;
        if n != out || !(1..=MAX_DIM).contains(&n) {
            return Err(Error::unsupported(format!("transform {:?}", self.name)));
        }
        let class = self.class_name();
        let dimension = match class {
            "Euler2DTransform"
            | "Rigid2DTransform"
            | "CenteredRigid2DTransform"
            | "Similarity2DTransform"
            | "CenteredSimilarity2DTransform" => 2,
            "Euler3DTransform"
            | "CenteredEuler3DTransform"
            | "VersorTransform"
            | "VersorRigid3DTransform"
            | "Similarity3DTransform"
            | "ScaleVersor3DTransform"
            | "ScaleSkewVersor3DTransform"
            | "ComposeScaleSkewVersor3DTransform"
            | "QuaternionRigidTransform"
            | "Rigid3DTransform" => 3,
            _ => n,
        };
        if dimension != n {
            return Err(Error::format(format!("transform {:?}", self.name)));
        }
        let count = match class {
            "AffineTransform"
            | "MatrixOffsetTransformBase"
            | "ScalableAffineTransform"
            | "Rigid3DTransform" => n * n + n,
            "CenteredAffineTransform" | "FixedCenterOfRotationAffineTransform" => n * n + 2 * n,
            "TranslationTransform" | "ScaleTransform" | "ScaleLogarithmicTransform" => n,
            "IdentityTransform" => 0,
            "Euler2DTransform" | "Rigid2DTransform" | "VersorTransform" => 3,
            "Similarity2DTransform" => 4,
            "CenteredRigid2DTransform" => 5,
            "CenteredSimilarity2DTransform" | "Euler3DTransform" | "VersorRigid3DTransform" => 6,
            "Similarity3DTransform" | "QuaternionRigidTransform" => 7,
            "CenteredEuler3DTransform" | "ScaleVersor3DTransform" => 9,
            "ComposeScaleSkewVersor3DTransform" => 12,
            "ScaleSkewVersor3DTransform" => 15,
            other => {
                return Err(Error::unsupported(format!(
                    "{other} is not a linear transform this crate evaluates"
                )));
            }
        };
        let p = &self.parameters;
        if p.len() != count {
            return Err(Error::format(format!(
                "{class} needs {count} parameters, got {}",
                p.len()
            )));
        }
        // The centre, for the classes that keep it in the fixed parameters.
        let center = || {
            self.fixed_parameters.get(..n).ok_or_else(|| {
                Error::format(format!("{class} needs {n} fixed parameters for its centre"))
            })
        };
        let identity: Vec<f64> = (0..n * n)
            .map(|k| if k % (n + 1) == 0 { 1.0 } else { 0.0 })
            .collect();
        let diagonal = |values: &[f64]| -> Vec<f64> {
            (0..n * n)
                .map(|k| {
                    if k % (n + 1) == 0 {
                        values[k / (n + 1)]
                    } else {
                        0.0
                    }
                })
                .collect()
        };
        let zero = [0.0; MAX_DIM];
        let (matrix, translation, center): (Vec<f64>, &[f64], &[f64]) = match class {
            "AffineTransform"
            | "MatrixOffsetTransformBase"
            | "ScalableAffineTransform"
            | "Rigid3DTransform" => (p[..n * n].to_vec(), &p[n * n..], center()?),
            "CenteredAffineTransform" => {
                (p[..n * n].to_vec(), &p[n * n + n..], &p[n * n..n * n + n])
            }
            // The last `n` parameters are not used by ITK.
            "FixedCenterOfRotationAffineTransform" => {
                (p[..n * n].to_vec(), &p[n * n..n * n + n], center()?)
            }
            "IdentityTransform" => (identity, &zero[..n], &zero[..n]),
            "TranslationTransform" => (identity, p, &zero[..n]),
            "ScaleTransform" => (diagonal(p), &zero[..n], center()?),
            "ScaleLogarithmicTransform" => {
                let scales: Vec<f64> = p.iter().map(|v| v.exp()).collect();
                (diagonal(&scales), &zero[..n], center()?)
            }
            "Euler2DTransform" | "Rigid2DTransform" => (rotation_2d(p[0], 1.0), &p[1..], center()?),
            "CenteredRigid2DTransform" => (rotation_2d(p[0], 1.0), &p[3..], &p[1..3]),
            "Similarity2DTransform" => (rotation_2d(p[1], p[0]), &p[2..], center()?),
            "CenteredSimilarity2DTransform" => (rotation_2d(p[1], p[0]), &p[4..], &p[2..4]),
            "Euler3DTransform" => {
                let zyx = self.fixed_parameters.get(3).is_some_and(|&v| v != 0.0);
                (euler([p[0], p[1], p[2]], zyx), &p[3..], center()?)
            }
            "CenteredEuler3DTransform" => {
                let zyx = self.fixed_parameters.get(3).is_some_and(|&v| v != 0.0);
                (euler([p[0], p[1], p[2]], zyx), &p[6..], &p[3..6])
            }
            "VersorTransform" => (versor([p[0], p[1], p[2]])?, &zero[..n], center()?),
            "QuaternionRigidTransform" => {
                (quaternion([p[0], p[1], p[2]], p[3]), &p[4..], center()?)
            }
            _ => {
                let mut m = versor([p[0], p[1], p[2]])?;
                match class {
                    "Similarity3DTransform" => m.iter_mut().for_each(|v| *v *= p[6]),
                    "ScaleVersor3DTransform" => {
                        for a in 0..3 {
                            m[4 * a] += p[6 + a] - 1.0;
                        }
                    }
                    "ScaleSkewVersor3DTransform" => {
                        for a in 0..3 {
                            m[4 * a] += p[6 + a] - 1.0;
                        }
                        // The skews fill the off-diagonal elements, row by row.
                        for (skew, k) in p[9..].iter().zip([1, 2, 3, 5, 6, 7]) {
                            m[k] += skew;
                        }
                    }
                    "ComposeScaleSkewVersor3DTransform" => {
                        // Rotation times scale times an upper triangular skew.
                        let scale_skew = [
                            p[6],
                            p[6] * p[9],
                            p[6] * p[10],
                            0.0,
                            p[7],
                            p[7] * p[11],
                            0.0,
                            0.0,
                            p[8],
                        ];
                        m = product(&m, &scale_skew);
                    }
                    _ => {}
                }
                (m, &p[3..6], center()?)
            }
        };
        Affine::centered(&matrix, translation, center)
    }
}

fn rotation_2d(angle: f64, scale: f64) -> Vec<f64> {
    let (s, c) = angle.sin_cos();
    vec![scale * c, -scale * s, scale * s, scale * c]
}

/// The product of two row-major 3 by 3 matrices.
fn product(a: &[f64], b: &[f64]) -> Vec<f64> {
    (0..9)
        .map(|k| (0..3).map(|i| a[k / 3 * 3 + i] * b[i * 3 + k % 3]).sum())
        .collect()
}

/// `Rz * Rx * Ry`, or `Rz * Ry * Rx` when ITK's `ComputeZYX` is set.
fn euler(angles: [f64; 3], zyx: bool) -> Vec<f64> {
    let [(sx, cx), (sy, cy), (sz, cz)] = angles.map(f64::sin_cos);
    let x = [1.0, 0.0, 0.0, 0.0, cx, -sx, 0.0, sx, cx];
    let y = [cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy];
    let z = [cz, -sz, 0.0, sz, cz, 0.0, 0.0, 0.0, 1.0];
    if zyx {
        product(&z, &product(&y, &x))
    } else {
        product(&z, &product(&x, &y))
    }
}

/// The matrix of a quaternion; one that is not of unit length also scales.
fn quaternion([x, y, z]: [f64; 3], w: f64) -> Vec<f64> {
    vec![
        w * w + x * x - y * y - z * z,
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        2.0 * (x * y + z * w),
        w * w - x * x + y * y - z * z,
        2.0 * (y * z - x * w),
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        w * w - x * x - y * y + z * z,
    ]
}

/// The rotation of a versor, the vector part of a unit quaternion.
fn versor(v: [f64; 3]) -> Result<Vec<f64>> {
    let square: f64 = v.iter().map(|a| a * a).sum();
    if square.is_nan() || square > 1.0 + 1e-6 {
        return Err(Error::format("versor is longer than one"));
    }
    Ok(quaternion(v, (1.0 - square).max(0.0).sqrt()))
}

/// `a` after `b`.
fn compose(a: &Affine, b: &Affine) -> Affine {
    let n = a.ndim;
    let mut out = Affine::identity(n);
    for r in 0..n {
        for c in 0..n {
            out.matrix[r][c] = (0..n).map(|i| a.matrix[r][i] * b.matrix[i][c]).sum();
        }
        out.offset[r] = a.offset[r] + (0..n).map(|i| a.matrix[r][i] * b.offset[i]).sum::<f64>();
    }
    out
}

/// The map of a whole file: its one transform, or the parts of a
/// `CompositeTransform`, the last of which applies first, as in ITK.
///
/// # Errors
///
/// If the file holds several transforms that are not a composite, or one of
/// them is not linear.
pub fn to_affine(records: &[TransformRecord]) -> Result<Affine> {
    match records {
        [first, parts @ ..] if first.class_name() == COMPOSITE => {
            let mut total: Option<Affine> = None;
            for part in parts {
                let next = part.to_affine()?;
                total = Some(match total {
                    Some(total) if total.ndim == next.ndim => compose(&total, &next),
                    Some(_) => return Err(Error::format("composite of mixed dimensions")),
                    None => next,
                });
            }
            total.ok_or_else(|| Error::format("empty composite transform"))
        }
        [only] => only.to_affine(),
        _ => Err(Error::unsupported(
            "a file of several transforms that are not a composite",
        )),
    }
}

/// Reads every transform of a file, in the order it lists them. A composite is
/// its own record, followed by its parts.
///
/// # Errors
///
/// If the file is malformed, too large, or of an unknown format.
pub fn read(path: impl AsRef<Path>) -> Result<Vec<TransformRecord>> {
    let path = path.as_ref();
    read_records(path).map_err(|e| naming(path, e))
}

fn read_records(path: &Path) -> Result<Vec<TransformRecord>> {
    let kind = kind(path)?;
    let mut bytes = Vec::new();
    File::open(path)?.take(LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > LIMIT {
        return Err(Error::format("transform file is too large"));
    }
    let records = match kind {
        Kind::Text => parse_text(&bytes)?,
        Kind::Matlab => parse_matlab(&bytes)?,
    };
    if records.is_empty() {
        return Err(Error::format("no transform in the file"));
    }
    Ok(records)
}

fn parse_text(bytes: &[u8]) -> Result<Vec<TransformRecord>> {
    let text = std::str::from_utf8(bytes).map_err(|_| Error::format("not a text file"))?;
    if !text.starts_with(MAGIC) {
        return Err(Error::format("not an ITK transform file"));
    }
    let values = |text: &str| -> Result<Vec<f64>> {
        text.split_whitespace()
            .map(|word| {
                word.parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| Error::format(format!("transform parameter {word:?}")))
            })
            .collect()
    };
    let mut records: Vec<TransformRecord> = Vec::new();
    // Which of the current record's two lists have been read.
    let mut seen = (false, false);
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, value) = line
            .split_once(':')
            .ok_or_else(|| Error::format(format!("transform file line {line:?}")))?;
        if key == "Transform" {
            records.push(TransformRecord::new(value.trim(), Vec::new(), Vec::new()));
            seen = (false, false);
            continue;
        }
        let record = records
            .last_mut()
            .ok_or_else(|| Error::format("parameters before any Transform line"))?;
        let (list, done) = match key {
            "Parameters" => (&mut record.parameters, &mut seen.0),
            "FixedParameters" => (&mut record.fixed_parameters, &mut seen.1),
            _ => return Err(Error::format(format!("transform file line {line:?}"))),
        };
        if std::mem::replace(done, true) {
            return Err(Error::format(format!("two {key} lines for one transform")));
        }
        *list = values(value)?;
    }
    Ok(records)
}

/// A named vector of a level 4 MATLAB file.
struct Matrix {
    name: String,
    values: Vec<f64>,
}

fn next_matrix(bytes: &mut &[u8]) -> Result<Matrix> {
    let truncated = || Error::format("MATLAB transform file is truncated");
    let header = bytes.split_off(..20).ok_or_else(truncated)?;
    // The first number says the byte order and the precision.
    let word = |i: usize, big: bool| {
        let b = [header[i], header[i + 1], header[i + 2], header[i + 3]];
        if big {
            i32::from_be_bytes(b)
        } else {
            i32::from_le_bytes(b)
        }
    };
    let (big, code) = match (word(0, false), word(0, true)) {
        (code @ (0 | 10), _) => (false, code),
        (_, code @ (1000 | 1010)) => (true, code - 1000),
        _ => return Err(Error::unsupported("MATLAB matrix type")),
    };
    let [rows, columns, imaginary, name_length] = [1, 2, 3, 4].map(|i| word(4 * i, big));
    if imaginary != 0 {
        return Err(Error::unsupported("complex MATLAB matrix"));
    }
    let length = usize::try_from(name_length)
        .ok()
        .filter(|n| (1..=NAME_LIMIT).contains(n))
        .ok_or_else(|| Error::format("MATLAB name length"))?;
    let name = bytes.split_off(..length).ok_or_else(truncated)?;
    let name = std::str::from_utf8(name)
        .map_err(|_| Error::format("MATLAB name"))?
        .trim_end_matches('\0')
        .to_string();
    let count = usize::try_from(rows)
        .ok()
        .zip(usize::try_from(columns).ok())
        .and_then(|(r, c)| r.checked_mul(c))
        .ok_or_else(|| Error::format("MATLAB matrix size"))?;
    let width = if code == 10 { 4 } else { 8 };
    let data = count
        .checked_mul(width)
        .and_then(|n| bytes.split_off(..n))
        .ok_or_else(truncated)?;
    let values = data
        .chunks_exact(width)
        .map(|c| {
            let mut b = [0u8; 8];
            b[..width].copy_from_slice(c);
            if big {
                b[..width].reverse();
            }
            if width == 4 {
                f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            } else {
                f64::from_le_bytes(b)
            }
        })
        .collect::<Vec<_>>();
    if !values.iter().all(|v| v.is_finite()) {
        return Err(Error::format("transform parameter is not finite"));
    }
    Ok(Matrix { name, values })
}

fn parse_matlab(mut bytes: &[u8]) -> Result<Vec<TransformRecord>> {
    let mut records = Vec::new();
    while !bytes.is_empty() {
        let parameters = next_matrix(&mut bytes)?;
        let fixed = next_matrix(&mut bytes)?;
        if fixed.name != "fixed" {
            return Err(Error::format("MATLAB transform without its fixed matrix"));
        }
        if parameters.name.starts_with(COMPOSITE) {
            return Err(Error::unsupported(
                "a composite in a MATLAB file, which keeps no record of its parts",
            ));
        }
        records.push(TransformRecord::new(
            parameters.name,
            parameters.values,
            fixed.values,
        ));
    }
    Ok(records)
}

/// Writes transforms. A composite is written as a `CompositeTransform` record
/// without parameters followed by its parts, in a text file only.
///
/// # Errors
///
/// If there is nothing to write, a name or parameter is unusable, or the file
/// cannot be written.
pub fn write(path: impl AsRef<Path>, records: &[TransformRecord]) -> Result<()> {
    let path = path.as_ref();
    write_records(path, records).map_err(|e| naming(path, e))
}

fn write_records(path: &Path, records: &[TransformRecord]) -> Result<()> {
    let kind = kind(path)?;
    if records.is_empty() {
        return Err(Error::invalid("no transform to write"));
    }
    for (at, record) in records.iter().enumerate() {
        if record.dimensions().is_none()
            || !record
                .name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || record.name.len() >= NAME_LIMIT
        {
            return Err(Error::invalid(format!("transform type {:?}", record.name)));
        }
        if !record
            .parameters
            .iter()
            .chain(&record.fixed_parameters)
            .all(|v| v.is_finite())
        {
            return Err(Error::invalid("transform parameter is not finite"));
        }
        if record.class_name() == COMPOSITE {
            if at != 0 || !record.parameters.is_empty() || !record.fixed_parameters.is_empty() {
                return Err(Error::invalid(
                    "a CompositeTransform comes first and has no parameters of its own",
                ));
            }
            if matches!(kind, Kind::Matlab) {
                return Err(Error::unsupported(
                    "ITK cannot keep the parts of a composite in a MATLAB file; write .tfm",
                ));
            }
        }
    }
    let out = match kind {
        Kind::Text => text_of(records).into_bytes(),
        Kind::Matlab => matlab_of(records)?,
    };
    raw::write_atomically(path, |w| Ok(w.write_all(&out)?))
}

fn text_of(records: &[TransformRecord]) -> String {
    let list = |values: &[f64], single: bool| {
        values
            .iter()
            .map(|&v| {
                if single {
                    (v as f32).to_string()
                } else {
                    v.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mut text = format!("{MAGIC} V1.0\n");
    for (at, record) in records.iter().enumerate() {
        text.push_str(&format!("#Transform {at}\nTransform: {}\n", record.name));
        if record.class_name() != COMPOSITE {
            text.push_str(&format!(
                "Parameters: {}\nFixedParameters: {}\n",
                list(&record.parameters, record.single()),
                list(&record.fixed_parameters, record.single()),
            ));
        }
    }
    text
}

fn matlab_of(records: &[TransformRecord]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for record in records {
        let single = record.single();
        for (name, values) in [
            (record.name.as_str(), &record.parameters),
            ("fixed", &record.fixed_parameters),
        ] {
            let too_large = || Error::invalid("too many transform parameters");
            let rows = i32::try_from(values.len()).map_err(|_| too_large())?;
            let length = i32::try_from(name.len() + 1).map_err(|_| too_large())?;
            for word in [if single { 10 } else { 0 }, rows, 1, 0, length] {
                out.extend_from_slice(&i32::to_le_bytes(word));
            }
            out.extend_from_slice(name.as_bytes());
            out.push(0);
            for &v in values {
                if single {
                    out.extend_from_slice(&(v as f32).to_le_bytes());
                } else {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    Ok(out)
}
