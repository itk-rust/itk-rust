//! ITK's text transform format (`#Insight Transform File V1.0`).

use std::io::Write;
use std::path::Path;

use itk_core::transform::Affine;
use itk_core::{Error, Result};

use crate::{naming, raw};

/// The largest transform file accepted.
const LIMIT: u64 = 64 * 1024;

/// Writes a linear transform as an ITK `AffineTransform`.
///
/// # Errors
///
/// If the file cannot be written.
pub fn write(path: impl AsRef<Path>, transform: &Affine) -> Result<()> {
    let path = path.as_ref();
    write_text(path, transform).map_err(|e| naming(path, e))
}

fn write_text(path: &Path, transform: &Affine) -> Result<()> {
    let n = transform.ndim;
    let mut parameters: Vec<String> = (0..n)
        .flat_map(|r| transform.matrix[r][..n].to_vec())
        .map(|v| v.to_string())
        .collect();
    // With a zero centre, the ITK translation is the offset.
    parameters.extend(transform.offset[..n].iter().map(f64::to_string));
    let text = format!(
        "#Insight Transform File V1.0\n#Transform 0\nTransform: AffineTransform_double_{n}_{n}\nParameters: {}\nFixedParameters: {}\n",
        parameters.join(" "),
        vec!["0"; n].join(" "),
    );
    raw::write_atomically(path, |w| Ok(w.write_all(text.as_bytes())?))
}

/// Reads one linear transform of any
/// [`MatrixTransformKind`](itk_core::registration_transform::MatrixTransformKind)
/// family. It comes back as the equivalent [`Affine`].
///
/// # Errors
///
/// If the file is malformed or holds another kind of transform.
pub fn read(path: impl AsRef<Path>) -> Result<Affine> {
    let path = path.as_ref();
    read_text(path).map_err(|e| naming(path, e))
}

fn read_text(path: &Path) -> Result<Affine> {
    if std::fs::metadata(path)?.len() > LIMIT {
        return Err(Error::format("transform file is too large"));
    }
    let text = std::fs::read_to_string(path)?;
    if !text.starts_with("#Insight Transform File") {
        return Err(Error::format("not an ITK transform file"));
    }
    let field = |name: &str| {
        let mut found = text.lines().filter_map(|l| l.strip_prefix(name));
        let first = found.next().map(str::trim);
        if found.next().is_some() {
            return Err(Error::unsupported("composite transform files"));
        }
        first.ok_or_else(|| Error::format(format!("no {name} line")))
    };
    let name = field("Transform:")?;
    let parts: Vec<&str> = name.split('_').collect();
    let [kind, _, n, _] = parts[..] else {
        return Err(Error::unsupported(format!("transform {name:?}")));
    };
    let n: usize = n
        .parse()
        .ok()
        .filter(|n| (1..=itk_core::MAX_DIM).contains(n))
        .ok_or_else(|| Error::unsupported(format!("transform {name:?}")))?;
    let parameters = field("Parameters:")?;
    let wrong_size = || Error::format(format!("transform {name:?} has the wrong dimension"));
    match kind {
        "AffineTransform" | "MatrixOffsetTransformBase" => {
            let p = raw::numbers::<f64>(parameters, n * n + n, "Parameters")?;
            let center = raw::numbers::<f64>(field("FixedParameters:")?, n, "FixedParameters")?;
            Affine::centered(&p[..n * n], &p[n * n..], &center)
        }
        "TranslationTransform" => {
            let t = raw::numbers::<f64>(parameters, n, "Parameters")?;
            let identity = Affine::identity(n);
            let matrix: Vec<f64> = (0..n)
                .flat_map(|r| identity.matrix[r][..n].to_vec())
                .collect();
            Affine::centered(&matrix, &t, &vec![0.0; n])
        }
        "IdentityTransform" => Ok(Affine::identity(n)),
        "Euler2DTransform" => {
            if n != 2 {
                return Err(wrong_size());
            }
            let p = raw::numbers::<f64>(parameters, 3, "Parameters")?;
            let center = raw::numbers::<f64>(field("FixedParameters:")?, 2, "FixedParameters")?;
            let (s, c) = p[0].sin_cos();
            Affine::centered(&[c, -s, s, c], &p[1..], &center)
        }
        "Euler3DTransform" => {
            if n != 3 {
                return Err(wrong_size());
            }
            let p = raw::numbers::<f64>(parameters, 6, "Parameters")?;
            // A fourth fixed parameter, when set, changes the rotation order.
            let fixed = field("FixedParameters:")?;
            let count = fixed.split_ascii_whitespace().count().clamp(3, 4);
            let fixed = raw::numbers::<f64>(fixed, count, "FixedParameters")?;
            let zyx = fixed.get(3).is_some_and(|&v| v != 0.0);
            let turn = |axis: usize, angle: f64| {
                let (s, c) = angle.sin_cos();
                let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut m = [0.0; 9];
                m[axis * 4] = 1.0;
                m[a * 4] = c;
                m[b * 4] = c;
                m[a * 3 + b] = -s;
                m[b * 3 + a] = s;
                m
            };
            let times = |x: [f64; 9], y: [f64; 9]| -> [f64; 9] {
                std::array::from_fn(|k| (0..3).map(|i| x[k / 3 * 3 + i] * y[i * 3 + k % 3]).sum())
            };
            let (x, y, z) = (turn(0, p[0]), turn(1, p[1]), turn(2, p[2]));
            let matrix = if zyx {
                times(z, times(y, x))
            } else {
                times(z, times(x, y))
            };
            Affine::centered(&matrix, &p[3..], &fixed[..3])
        }
        "VersorRigid3DTransform" => {
            if n != 3 {
                return Err(wrong_size());
            }
            let p = raw::numbers::<f64>(parameters, 6, "Parameters")?;
            let center = raw::numbers::<f64>(field("FixedParameters:")?, 3, "FixedParameters")?;
            // The vector part of a unit quaternion; the scalar part follows.
            let [x, y, z] = [p[0], p[1], p[2]];
            let square = x * x + y * y + z * z;
            if square.is_nan() || square > 1.0 + 1e-6 {
                return Err(Error::format("versor is longer than one"));
            }
            let w = (1.0 - square).max(0.0).sqrt();
            let matrix = [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ];
            Affine::centered(&matrix, &p[3..], &center)
        }
        // The other linear families.
        _ => crate::registration_transform_file::linear(&text),
    }
}
