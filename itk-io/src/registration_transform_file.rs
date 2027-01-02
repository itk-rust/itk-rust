//! Any transform of [`itk_core::registration_transform`] in ITK's text
//! transform format: linear transforms, B-spline and displacement field
//! transforms, and composites of them.
//!
//! [`crate::transform_file`] reads and writes plain affine maps.

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::path::Path;

use itk_core::registration_transform::{
    BSplineTransform, CompositeTransform, DisplacementFieldTransform, MatrixTransform,
    MatrixTransformKind, ParametricTransform,
};
use itk_core::{Error, MAX_DIM, Result};

use crate::{naming, raw};

/// The largest transform file accepted.
const LIMIT: u64 = 1 << 28;

/// Writes a transform as ITK would.
///
/// # Errors
///
/// If a composite holds a composite, or the file cannot be written.
pub fn write(path: impl AsRef<Path>, transform: &dyn ParametricTransform) -> Result<()> {
    let path = path.as_ref();
    let text = format(transform).map_err(|e| naming(path, e))?;
    raw::write_atomically(path, |w| Ok(w.write_all(text.as_bytes())?)).map_err(|e| naming(path, e))
}

fn format(transform: &dyn ParametricTransform) -> Result<String> {
    let mut text = String::from("#Insight Transform File V1.0\n");
    let members = transform.members();
    let mut list: Vec<&dyn ParametricTransform> = vec![transform];
    if let Some(members) = members {
        if members.iter().any(|m| m.members().is_some()) {
            return Err(Error::unsupported("a composite inside a composite"));
        }
        list.extend(members.iter().map(|m| &**m));
    }
    for (k, t) in list.into_iter().enumerate() {
        let _ = writeln!(text, "#Transform {k}\nTransform: {}", t.type_name());
        // A composite's values are those of its members.
        if t.members().is_none() {
            for (name, values) in [
                ("Parameters", t.parameters()),
                ("FixedParameters", t.fixed_parameters()),
            ] {
                let _ = write!(text, "{name}:");
                for v in values {
                    let _ = write!(text, " {v}");
                }
                text.push('\n');
            }
        }
    }
    Ok(text)
}

/// Reads the transform in an ITK transform file.
///
/// # Errors
///
/// If the file is malformed, holds several transforms that are not a
/// composite, or holds an unsupported kind.
pub fn read(path: impl AsRef<Path>) -> Result<Box<dyn ParametricTransform>> {
    let path = path.as_ref();
    read_text(path).map_err(|e| naming(path, e))
}

/// One transform's lines.
#[derive(Default)]
struct Entry<'a> {
    name: &'a str,
    parameters: Option<&'a str>,
    fixed: Option<&'a str>,
}

fn read_text(path: &Path) -> Result<Box<dyn ParametricTransform>> {
    let file = std::fs::File::open(path)?;
    let mut text = String::new();
    file.take(LIMIT + 1).read_to_string(&mut text)?;
    if text.len() as u64 > LIMIT {
        return Err(Error::format("transform file is too large"));
    }
    parse(&text)
}

fn parse(text: &str) -> Result<Box<dyn ParametricTransform>> {
    if !text.starts_with("#Insight Transform File") {
        return Err(Error::format("not an ITK transform file"));
    }
    let mut entries: Vec<Entry> = Vec::new();
    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, value) = line
            .split_once(':')
            .ok_or_else(|| Error::format("a transform file line has no colon"))?;
        let value = value.trim();
        if key == "Transform" {
            if entries.len() > 256 {
                return Err(Error::format("too many transforms"));
            }
            entries.push(Entry {
                name: value,
                ..Entry::default()
            });
            continue;
        }
        let entry = entries
            .last_mut()
            .ok_or_else(|| Error::format("a value before any transform"))?;
        let slot = match key {
            "Parameters" => &mut entry.parameters,
            "FixedParameters" => &mut entry.fixed,
            _ => return Err(Error::format(format!("unknown field {key:?}"))),
        };
        if slot.replace(value).is_some() {
            return Err(Error::format(format!("two {key} lines")));
        }
    }
    let (first, rest) = entries
        .split_first()
        .ok_or_else(|| Error::format("no transform"))?;
    if first.name.starts_with("CompositeTransform_") {
        let (_, n) = kind_of(first.name)?;
        let mut composite = CompositeTransform::new(n)?;
        for entry in rest {
            composite.add_transform(build(entry)?)?;
        }
        return Ok(Box::new(composite));
    }
    if !rest.is_empty() {
        return Err(Error::unsupported(
            "several transforms that are not a composite",
        ));
    }
    build(first)
}

/// The class and dimension of a name such as `Euler3DTransform_double_3_3`.
fn kind_of(name: &str) -> Result<(&str, usize)> {
    let unsupported = || Error::unsupported(format!("transform {name:?}"));
    let parts: Vec<&str> = name.split('_').collect();
    let [kind, "double" | "float", input, output] = parts[..] else {
        return Err(unsupported());
    };
    let n: usize = input
        .parse()
        .ok()
        .filter(|n| (1..=MAX_DIM).contains(n) && input == output)
        .ok_or_else(unsupported)?;
    Ok((kind, n))
}

fn numbers(text: Option<&str>) -> Result<Vec<f64>> {
    text.unwrap_or_default()
        .split_ascii_whitespace()
        .map(|v| {
            v.parse::<f64>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or_else(|| Error::format(format!("{v:?} is not a finite number")))
        })
        .collect()
}

fn build(entry: &Entry) -> Result<Box<dyn ParametricTransform>> {
    let (kind, n) = kind_of(entry.name)?;
    let parameters = numbers(entry.parameters)?;
    let fixed = numbers(entry.fixed)?;
    match kind {
        "BSplineTransform" => {
            return Ok(Box::new(BSplineTransform::from_itk(
                n,
                &fixed,
                &parameters,
            )?));
        }
        "DisplacementFieldTransform" => {
            return Ok(Box::new(DisplacementFieldTransform::from_itk(
                n,
                &fixed,
                &parameters,
            )?));
        }
        _ => {}
    }
    let kind = match kind {
        "MatrixOffsetTransformBase" => MatrixTransformKind::Affine,
        "Rigid2DTransform" => MatrixTransformKind::Euler2D,
        other => MatrixTransformKind::ALL
            .into_iter()
            .find(|k| k.name() == other)
            .ok_or_else(|| Error::unsupported(format!("transform kind {other}")))?,
    };
    if parameters.len() != kind.number_of_parameters(n)? {
        return Err(Error::format(format!(
            "{}: wrong number of parameters",
            entry.name
        )));
    }
    let mut transform = MatrixTransform::new(kind, n, &[])?;
    use MatrixTransformKind as K;
    match kind {
        K::Identity | K::Translation => {}
        K::Euler3D | K::CenteredEuler3D => {
            // A fourth value, when set, changes the rotation order.
            if !(3..=4).contains(&fixed.len()) {
                return Err(Error::format("Euler3D needs a centre"));
            }
            transform.set_center(&fixed[..3])?;
            transform.set_compute_zyx(fixed.get(3).is_some_and(|&v| v != 0.0))?;
        }
        _ => {
            if fixed.len() != n {
                return Err(Error::format(format!("{}: needs a centre", entry.name)));
            }
            transform.set_center(&fixed)?;
        }
    }
    // A versor longer than one is not rescaled but refused.
    let versor = matches!(
        kind,
        K::Versor
            | K::VersorRigid3D
            | K::Similarity3D
            | K::ScaleVersor3D
            | K::ScaleSkewVersor3D
            | K::ComposeScaleSkewVersor3D
    );
    if versor && parameters[..3].iter().map(|v| v * v).sum::<f64>() > 1.0 + 1e-6 {
        return Err(Error::format("versor is longer than one"));
    }
    transform.set_parameters(&parameters)?;
    Ok(Box::new(transform))
}

/// The one linear transform of a file, for [`crate::transform_file`].
pub(crate) fn linear(text: &str) -> Result<itk_core::transform::Affine> {
    parse(text)?
        .as_affine()
        .ok_or_else(|| Error::unsupported("the transform is not linear"))
}
