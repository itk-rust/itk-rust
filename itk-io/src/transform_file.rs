//! ITK's text transform format (`#Insight Transform File V1.0`).

use std::io::Write;
use std::path::Path;

use itk_core::transform::Affine;
use itk_core::{Error, Result};

use crate::raw;

/// The largest transform file accepted.
const LIMIT: u64 = 64 * 1024;

/// Writes a linear transform as an ITK `AffineTransform`.
///
/// # Errors
///
/// If the file cannot be written.
pub fn write(path: impl AsRef<Path>, transform: &Affine) -> Result<()> {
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
    raw::write_atomically(path.as_ref(), |w| Ok(w.write_all(text.as_bytes())?))
}

/// Reads one affine or translation transform.
///
/// # Errors
///
/// If the file is malformed or holds another kind of transform.
pub fn read(path: impl AsRef<Path>) -> Result<Affine> {
    if std::fs::metadata(path.as_ref())?.len() > LIMIT {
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
        other => Err(Error::unsupported(format!("transform kind {other}"))),
    }
}
