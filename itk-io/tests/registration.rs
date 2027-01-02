//! Transform files for the registration family. `interop/registration.py`
//! exchanges them with ITK.

#![allow(clippy::unwrap_used)]

use itk_core::Geometry;
use itk_core::registration_field::DisplacementField;
use itk_core::registration_transform::{
    BSplineTransform, CompositeTransform, DisplacementFieldTransform, MatrixTransform,
    MatrixTransformKind, ParametricTransform,
};
use itk_io::registration_transform_file::{read, write};

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("itk-registration-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn round_trip(t: &dyn ParametricTransform, name: &str) {
    let path = scratch(name);
    write(&path, t).unwrap();
    let back = read(&path).unwrap();
    assert_eq!(back.type_name(), t.type_name());
    let p = [1.5, -2.5, 3.5, 0.0];
    let (a, b) = (t.transform_point(&p), back.transform_point(&p));
    for k in 0..t.ndim() {
        assert!((a[k] - b[k]).abs() < 1e-9, "{name}: {a:?} and {b:?}");
    }
}

#[test]
fn every_kind_survives_a_file() {
    for kind in MatrixTransformKind::ALL {
        for ndim in [2, 3] {
            let center = [1.0, 2.0, 3.0];
            let Ok(mut t) = MatrixTransform::new(kind, ndim, &center[..ndim]) else {
                continue;
            };
            let p: Vec<f64> = t.parameters().iter().map(|v| v + 0.03).collect();
            t.set_parameters(&p).unwrap();
            round_trip(&t, &format!("{}-{ndim}.tfm", kind.name()));
        }
    }
    let mut spline = BSplineTransform::new(&[0.0, 0.0], &[8.0, 8.0], &[2, 2], &[]).unwrap();
    let p: Vec<f64> = (0..spline.number_of_parameters())
        .map(|k| (k % 7) as f64 * 0.1)
        .collect();
    spline.set_parameters(&p).unwrap();
    round_trip(&spline, "spline.tfm");
    let field = DisplacementField::new(
        Geometry::new(&[4, 4]).unwrap(),
        vec![vec![0.5; 16], vec![-0.5; 16]],
    )
    .unwrap();
    let field = DisplacementFieldTransform::new(field).unwrap();
    round_trip(&field, "field.tfm");
    let mut both = CompositeTransform::new(2).unwrap();
    both.add_transform(Box::new(spline)).unwrap();
    both.add_transform(Box::new(field)).unwrap();
    round_trip(&both, "composite.tfm");
}

#[test]
fn damaged_files_are_refused() {
    let header = "#Insight Transform File V1.0\n#Transform 0\n";
    for (name, body) in [
        ("empty", ""),
        (
            "unknown",
            "Transform: NoSuchTransform_double_3_3\nParameters: 1\nFixedParameters: 0\n",
        ),
        (
            "short",
            "Transform: Euler3DTransform_double_3_3\nParameters: 1 2\nFixedParameters: 0 0 0\n",
        ),
        (
            "versor",
            "Transform: VersorRigid3DTransform_double_3_3\nParameters: 2 0 0 0 0 0\nFixedParameters: 0 0 0\n",
        ),
        (
            "spline",
            "Transform: BSplineTransform_double_2_2\nParameters: 1\nFixedParameters: 1e9 1e9 0 0 1 1 1 0 0 1\n",
        ),
        (
            "field",
            "Transform: DisplacementFieldTransform_double_2_2\nParameters: 1\nFixedParameters: 1e9 1e9 0 0 1 1 1 0 0 1\n",
        ),
        (
            "nan",
            "Transform: TranslationTransform_double_2_2\nParameters: nan 0\nFixedParameters:\n",
        ),
    ] {
        let path = scratch(&format!("{name}.tfm"));
        std::fs::write(&path, format!("{header}{body}")).unwrap();
        assert!(read(&path).is_err(), "{name}");
    }
}
