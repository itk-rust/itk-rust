//! The core-only surface, as a dependency with `default-features = false` sees
//! it. Downstream crates (such as `mri-process`) build on these calls.

#![allow(clippy::unwrap_used, reason = "a test fails by panicking")]

use itk::{Geometry, Image};

#[test]
fn a_caller_can_build_and_edit_a_grid_without_any_feature() {
    let grid = Geometry::new(&[4, 3, 2])
        .and_then(|g| g.with_spacing(&[0.5, 1.0, 2.0]))
        .unwrap();
    let mut image = Image::filled(grid, 0.0_f64).unwrap();
    image.data_mut()[5] = 1.5;
    assert_eq!(image.data().len(), 24);
    assert_eq!(image.geometry().size(), [4, 3, 2]);
    assert_eq!(image.geometry().spacing(), [0.5, 1.0, 2.0]);
}
