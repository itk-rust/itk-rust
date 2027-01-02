//! Transforms and interpolators. `interop/registration.py` compares them with
//! ITK; these tests hold what must be true without it.

#![allow(clippy::unwrap_used)]

use itk_core::registration_field::DisplacementField;
use itk_core::registration_interpolate::Interpolator;
use itk_core::registration_transform::{
    BSplineTransform, CompositeTransform, DisplacementFieldTransform, MatrixTransform,
    MatrixTransformKind, ParametricTransform,
};
use itk_core::{Geometry, Image, MAX_DIM, Point};

/// Every transform's Jacobian is the derivative of its own points.
fn check_jacobian(transform: &mut dyn ParametricTransform, point: Point) {
    let ndim = transform.ndim();
    let start = transform.parameters();
    let mut column = Vec::new();
    transform.jacobian(&point, &mut column);
    let mut dense = vec![[0.0; MAX_DIM]; start.len()];
    for (j, v) in column {
        for a in 0..ndim {
            dense[j][a] += v[a];
        }
    }
    for (j, want) in dense.iter().enumerate() {
        let mut p = start.clone();
        p[j] += 1e-6;
        transform.set_parameters(&p).unwrap();
        let high = transform.transform_point(&point);
        p[j] -= 2e-6;
        transform.set_parameters(&p).unwrap();
        let low = transform.transform_point(&point);
        for a in 0..ndim {
            let numeric = (high[a] - low[a]) / 2e-6;
            assert!(
                (numeric - want[a]).abs() < 1e-4,
                "{} parameter {j} axis {a}: {numeric} and {}",
                transform.type_name(),
                want[a]
            );
        }
    }
    transform.set_parameters(&start).unwrap();
}

#[test]
fn matrix_jacobians_are_derivatives() {
    for kind in MatrixTransformKind::ALL {
        for ndim in [2, 3] {
            let center = [3.0, -5.0, 7.0];
            let Ok(mut t) = MatrixTransform::new(kind, ndim, &center[..ndim]) else {
                continue;
            };
            let p: Vec<f64> = t
                .parameters()
                .iter()
                .enumerate()
                .map(|(k, v)| v + 0.01 * (k % 5) as f64 + 0.02)
                .collect();
            t.set_parameters(&p).unwrap();
            check_jacobian(&mut t, [11.0, 13.0, -17.0, 0.0]);
        }
    }
}

#[test]
fn a_versor_longer_than_one() {
    let mut rigid = MatrixTransform::new(MatrixTransformKind::VersorRigid3D, 3, &[0.0; 3]).unwrap();
    rigid
        .set_parameters(&[1.5, 0.0, 0.0, 0.0, 0.0, 0.0])
        .unwrap();
    assert!(rigid.parameters()[0] < 1.0);
    let mut versor = MatrixTransform::new(MatrixTransformKind::Versor, 3, &[0.0; 3]).unwrap();
    assert!(versor.set_parameters(&[1.5, 0.0, 0.0]).is_err());
    assert_eq!(versor.parameters(), [0.0; 3]);
}

#[test]
fn bspline_of_zeros_is_the_identity() {
    let mut t = BSplineTransform::new(&[0.0, 0.0], &[30.0, 20.0], &[3, 2], &[]).unwrap();
    assert_eq!(t.number_of_parameters(), 2 * 6 * 5);
    let p = [12.0, 7.0, 0.0, 0.0];
    assert_eq!(t.transform_point(&p), p);
    check_jacobian(&mut t, p);
    assert!(BSplineTransform::new(&[0.0], &[1.0], &[0], &[]).is_err());
    assert!(BSplineTransform::from_itk(2, &t.fixed_parameters(), &[0.0; 7]).is_err());
}

#[test]
fn displacement_fields_and_composites() {
    let geometry = Geometry::new(&[4, 3]).unwrap();
    assert!(DisplacementField::new(geometry.clone(), vec![vec![0.0; 12]]).is_err());
    let field = DisplacementField::new(geometry, vec![vec![2.0; 12], vec![-1.0; 12]]).unwrap();
    let shift = DisplacementFieldTransform::new(field).unwrap();
    assert_eq!(
        shift.transform_point(&[1.0, 1.0, 0.0, 0.0])[..2],
        [3.0, 0.0]
    );
    // Outside the grid nothing moves.
    assert_eq!(
        shift.transform_point(&[9.0, 1.0, 0.0, 0.0])[..2],
        [9.0, 1.0]
    );

    let mut scale = MatrixTransform::new(MatrixTransformKind::Scale, 2, &[]).unwrap();
    scale.set_parameters(&[2.0, 2.0]).unwrap();
    let mut both = CompositeTransform::new(2).unwrap();
    both.add_transform(Box::new(scale)).unwrap();
    both.add_transform(Box::new(shift)).unwrap();
    // The transform added last is applied first.
    assert_eq!(both.transform_point(&[1.0, 1.0, 0.0, 0.0])[..2], [6.0, 0.0]);
}

#[test]
fn interpolators_pass_through_the_samples() {
    let geometry = Geometry::new(&[7, 6]).unwrap();
    let data: Vec<f32> = (0..42).map(|k| ((k * 13) % 11) as f32).collect();
    let image = Image::new(geometry, data).unwrap();
    for method in [
        Interpolator::NearestNeighbor,
        Interpolator::Linear,
        Interpolator::BSpline { order: 3 },
        Interpolator::BSpline { order: 5 },
    ] {
        let prepared = method.prepare(&image).unwrap();
        for k in 0..42 {
            let index = [(k % 7) as f64, (k / 7) as f64, 0.0, 0.0];
            let got = prepared.evaluate(&index).unwrap();
            assert!(
                (got - f64::from(image.data()[k])).abs() < 1e-8,
                "{method:?}"
            );
        }
        assert_eq!(prepared.evaluate(&[-1.0, 0.0, 0.0, 0.0]), None);
    }
    assert!(Interpolator::BSpline { order: 6 }.prepare(&image).is_err());
    let gaussian = Interpolator::Gaussian {
        sigma: 0.0,
        alpha: 1.0,
    };
    assert!(gaussian.prepare(&image).is_err());
}
