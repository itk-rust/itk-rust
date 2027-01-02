//! Tests of the morphology, labelling, region growing, and watershed functions.
//! `interop/morphology.py` compares the same functions with ITK.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

use itk_core::{Geometry, Image};
use itk_segmentation::*;

const FACE: Connectivity = Connectivity::Face;

fn picture(rows: &[&str]) -> Image<u8> {
    let geometry = Geometry::new(&[rows[0].len(), rows.len()]).unwrap();
    Image::from_fn(geometry, |i| u8::from(rows[i[1]].as_bytes()[i[0]] == b'#')).unwrap()
}

fn digits(rows: &[&str]) -> Image<u8> {
    let geometry = Geometry::new(&[rows[0].len(), rows.len()]).unwrap();
    Image::from_fn(geometry, |i| rows[i[1]].as_bytes()[i[0]] - b'0').unwrap()
}

fn line(values: &[i16]) -> Image<i16> {
    Image::new(Geometry::new(&[values.len()]).unwrap(), values.to_vec()).unwrap()
}

#[test]
fn ball_cross_and_box_have_the_shapes_of_itk() {
    let count = |k: FlatStructuringElement| k.offsets().len();
    assert_eq!(count(FlatStructuringElement::box_(&[2, 1]).unwrap()), 15);
    assert_eq!(count(FlatStructuringElement::cross(&[2, 3]).unwrap()), 11);
    assert_eq!(count(FlatStructuringElement::ball(&[2, 2]).unwrap()), 21);
    let parametric = FlatStructuringElement::ball_parametric(&[2, 2]).unwrap();
    assert_eq!(count(parametric), 13);
}

#[test]
fn structuring_elements_are_checked() {
    assert!(FlatStructuringElement::box_(&[]).is_err());
    assert!(FlatStructuringElement::box_(&[65]).is_err());
    assert!(FlatStructuringElement::ball(&[1, 1, 1, 1, 1]).is_err());
    assert!(FlatStructuringElement::box_(&[64, 64, 64, 64]).is_err());
    let flat = FlatStructuringElement::box_(&[1]).unwrap();
    assert!(grayscale_dilate(&picture(&["#.", ".."]), &flat).is_err());
}

#[test]
fn dilation_and_erosion_take_extremes_inside_the_image() {
    let image = line(&[5, 1, 9, 3, 3, 7, 2]);
    let kernel = FlatStructuringElement::box_(&[1]).unwrap();
    let grown = grayscale_dilate(&image, &kernel).unwrap();
    assert_eq!(grown.data(), [5, 9, 9, 9, 7, 7, 7]);
    let shrunk = grayscale_erode(&image, &kernel).unwrap();
    assert_eq!(shrunk.data(), [1, 1, 1, 3, 3, 2, 2]);
    let wide = FlatStructuringElement::box_(&[50]).unwrap();
    assert_eq!(grayscale_dilate(&image, &wide).unwrap().data(), [9; 7]);
}

#[test]
fn large_images_give_the_same_result_as_a_direct_search() {
    // Big enough to be shared between processors.
    let size = [97, 131];
    let image = Image::from_fn(Geometry::new(&size).unwrap(), |i| {
        ((i[0] * 31 + i[1] * 17 + i[0] * i[1]) % 251) as u8
    })
    .unwrap();
    let kernel = FlatStructuringElement::ball(&[5, 3]).unwrap();
    let out = grayscale_dilate(&image, &kernel).unwrap();
    for y in 0..size[1] {
        for x in 0..size[0] {
            let expected = kernel
                .offsets()
                .iter()
                .filter_map(|step| {
                    let i = x.checked_add_signed(step[0])?;
                    let j = y.checked_add_signed(step[1])?;
                    image.get(&[i, j])
                })
                .max();
            assert_eq!(out.get(&[x, y]), expected, "at {x} {y}");
        }
    }
}

#[test]
fn opening_and_closing_and_top_hats_separate_detail() {
    let image = line(&[0, 0, 9, 0, 0, 5, 5, 5, 0, 5, 5]);
    let kernel = FlatStructuringElement::box_(&[1]).unwrap();
    let opened = grayscale_morphological_opening(&image, &kernel).unwrap();
    assert_eq!(opened.data(), [0, 0, 0, 0, 0, 5, 5, 5, 0, 5, 5]);
    let closed = grayscale_morphological_closing(&image, &kernel).unwrap();
    assert_eq!(closed.data(), [0, 0, 9, 5, 5, 5, 5, 5, 5, 5, 5]);
    let white = white_top_hat(&image, &kernel).unwrap();
    assert_eq!(white.data(), [0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0]);
    let black = black_top_hat(&image, &kernel).unwrap();
    assert_eq!(black.data(), [0, 0, 0, 5, 5, 0, 0, 0, 5, 0, 0]);
    let extreme = line(&[i16::MIN, i16::MAX]);
    let gradient = morphological_gradient(&extreme, &kernel).unwrap();
    assert_eq!(gradient.data(), [i16::MAX; 2]);
}

#[test]
fn reconstruction_spreads_only_under_the_mask() {
    let mask = line(&[5, 5, 1, 6, 6, 6, 0, 4]);
    let marker = line(&[0, 3, 0, 0, 0, 2, 0, 0]);
    let out = reconstruction_by_dilation(&marker, &mask, FACE).unwrap();
    assert_eq!(out.data(), [3, 3, 1, 2, 2, 2, 0, 0]);
    assert!(reconstruction_by_dilation(&mask, &marker, FACE).is_err());
    assert!(reconstruction_by_erosion(&marker, &mask, FACE).is_err());
    let step = grayscale_geodesic_dilate(&marker, &mask, FACE).unwrap();
    assert_eq!(step.data(), [3, 3, 1, 0, 2, 2, 0, 0]);
}

#[test]
fn heights_and_extrema() {
    let image = line(&[0, 9, 0, 3, 0, 5, 5, 0]);
    let tops = regional_maxima(&image, FACE, true).unwrap();
    assert_eq!(tops.data(), [0, 1, 0, 1, 0, 1, 1, 0]);
    let valued = valued_regional_maxima(&image, FACE).unwrap();
    assert_eq!(valued.data()[..3], [i16::MIN, 9, i16::MIN]);
    let cut = h_maxima(&image, 4.0, FACE).unwrap();
    assert_eq!(cut.data(), [0, 5, 0, 0, 0, 1, 1, 0]);
    let peaks = h_convex(&image, 4.0, FACE).unwrap();
    assert_eq!(peaks.data(), [0, 4, 0, 3, 0, 4, 4, 0]);
    assert!(h_maxima(&image, 0.5, FACE).is_err());
    assert!(h_maxima(&image, -1.0, FACE).is_err());
    let flat = line(&[2, 2]);
    assert_eq!(regional_minima(&flat, FACE, false).unwrap().data(), [0, 0]);
    assert_eq!(regional_minima(&flat, FACE, true).unwrap().data(), [1, 1]);
}

#[test]
fn nan_is_refused() {
    let geometry = Geometry::new(&[2]).unwrap();
    let image = Image::new(geometry, vec![f32::NAN, 1.0]).unwrap();
    let kernel = FlatStructuringElement::box_(&[1]).unwrap();
    assert!(grayscale_erode(&image, &kernel).is_err());
    assert!(regional_maxima(&image, FACE, true).is_err());
    assert!(morphological_watershed(&image, 0.0, true, FACE).is_err());
}

#[test]
fn fillhole_and_grind_peak_spare_what_touches_the_border() {
    let image = digits(&["5555", "5155", "5595", "5555"]);
    let filled = grayscale_fillhole(&image, FACE).unwrap();
    assert_eq!(filled.get(&[1, 1]), Some(5));
    let ground = grayscale_grind_peak(&image, FACE).unwrap();
    assert_eq!(ground.get(&[2, 2]), Some(5));
}

#[test]
fn binary_filters_leave_other_values_alone() {
    let image = line(&[0, 7, 2, 2, 2, 0, 0]);
    let kernel = FlatStructuringElement::box_(&[1]).unwrap();
    let grown = binary_dilate(&image, &kernel, 2).unwrap();
    assert_eq!(grown.data(), [0, 2, 2, 2, 2, 2, 0]);
    let shrunk = binary_erode(&image, &kernel, 2, -1).unwrap();
    assert_eq!(shrunk.data(), [0, 7, -1, 2, -1, 0, 0]);
}

#[test]
fn thinning_leaves_the_pixel_that_itk_leaves() {
    let thinned = binary_thinning(&picture(&["....", ".##.", ".##.", "...."])).unwrap();
    assert_eq!(thinned, picture(&["....", ".#..", "....", "...."]));
    let cube = Image::filled(Geometry::new(&[3, 3, 3]).unwrap(), 1u8).unwrap();
    assert!(binary_thinning(&cube).is_err());
}

#[test]
fn pruning_shortens_spurs_as_itk_does() {
    let spur = picture(&[
        "..............",
        "......#.......",
        "......#.......",
        "......#.......",
        "..##########..",
        "..............",
    ]);
    // What ITK returns for one iteration: each pass scans once, in place.
    let pruned = picture(&[
        "..............",
        "..............",
        "..............",
        "......#.......",
        ".....######...",
        "..............",
    ]);
    assert_eq!(binary_pruning(&spur, 1).unwrap(), pruned);
}

#[test]
fn labels_follow_raster_order_and_can_be_sorted() {
    let mask = picture(&["#..", "...", ".##"]);
    let found = connected_component(&mask, FACE).unwrap();
    assert_eq!((found.count, found.sizes.clone()), (2, vec![1, 2]));
    let sorted = relabel_component(&found.labels, 0, true).unwrap();
    assert_eq!(sorted.labels.get(&[1, 2]), Some(1));
    assert_eq!(sorted.sizes, [2, 1]);
    let large = relabel_component(&found.labels, 2, false).unwrap();
    assert_eq!(large.count, 1);
    assert_eq!(large.labels.get(&[0, 0]), Some(0));
    assert!(relabel_component(&line(&[-1]), 0, true).is_err());
}

#[test]
fn scalar_components_split_at_steps() {
    let image = line(&[1, 2, 3, 9, 9, 3]);
    let found = scalar_connected_component(&image, 1.0, None, FACE).unwrap();
    assert_eq!(found.labels.data(), [1, 1, 1, 2, 2, 3]);
    assert!(scalar_connected_component(&image, -1.0, None, FACE).is_err());
}

#[test]
fn region_growing_from_seeds() {
    let image = line(&[10, 11, 10, 11, 50, 51, 90]);
    let seeds = [vec![1]];
    let grown = neighborhood_connected(&image, &seeds, 0.0, 20.0, &[1]).unwrap();
    assert_eq!(grown.data(), [1, 1, 1, 0, 0, 0, 0]);
    let region = confidence_connected(&image, &seeds, ConfidenceConnected::default()).unwrap();
    assert_eq!(region.mask.data(), [1, 1, 1, 1, 0, 0, 0]);
    let isolated =
        isolated_connected(&image, &seeds, &[vec![6]], IsolatedConnected::default()).unwrap();
    assert_eq!(isolated.mask.data(), [1, 1, 1, 1, 1, 1, 0]);
    assert!(!isolated.thresholding_failed);
    assert!(isolated.isolated_value >= 51.0 && isolated.isolated_value < 90.0);
    assert!(confidence_connected(&image, &[], ConfidenceConnected::default()).is_err());
    assert!(neighborhood_connected(&image, &[vec![7]], 0.0, 1.0, &[1]).is_err());
    let zero = IsolatedConnected {
        isolated_value_tolerance: 0.0,
        ..IsolatedConnected::default()
    };
    assert!(isolated_connected(&image, &seeds, &[vec![6]], zero).is_err());
}

#[test]
fn watershed_marks_where_basins_meet() {
    let image = line(&[0, 1, 2, 3, 2, 1, 0]);
    let with_line = morphological_watershed(&image, 0.0, true, FACE).unwrap();
    assert_eq!(with_line.data(), [1, 1, 1, 0, 2, 2, 2]);
    let without = morphological_watershed(&image, 0.0, false, FACE).unwrap();
    assert_eq!(without.data(), [1, 1, 1, 1, 2, 2, 2]);
    // A level above the ridge joins the basins.
    let joined = morphological_watershed(&image, 4.0, true, FACE).unwrap();
    assert_eq!(joined.data(), [1; 7]);
}
