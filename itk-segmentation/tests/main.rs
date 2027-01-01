//! Tests of `itk-segmentation`.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

use itk_core::{Geometry, Image};
use itk_segmentation::*;

fn picture(rows: &[&str]) -> Image<u8> {
    let geometry = Geometry::new(&[rows[0].len(), rows.len()]).unwrap();
    Image::from_fn(geometry, |i| u8::from(rows[i[1]].as_bytes()[i[0]] == b'#')).unwrap()
}

#[test]
fn otsu_separates_two_classes() {
    let image = Image::from_fn(Geometry::new(&[20, 20]).unwrap(), |i| {
        if i[0] < 10 {
            20i16 + (i[1] % 3) as i16
        } else {
            900 + (i[1] % 5) as i16
        }
    })
    .unwrap();
    let (mask, threshold) = otsu(&image, 256).unwrap();
    assert!(threshold > 22.0 && threshold < 900.0, "{threshold}");
    assert_eq!(mask.data().iter().filter(|&&m| m == 1).count(), 200);
}

#[test]
fn components_are_ordered_by_size_and_respect_connectivity() {
    let mask = picture(&["#....", ".#...", "...##", "...##"]);
    let face = connected_components(&mask, Connectivity::Face).unwrap();
    assert_eq!((face.count, face.sizes.clone()), (3, vec![4, 1, 1]));
    assert_eq!(face.labels.get(&[4, 3]), Some(1));
    let full = connected_components(&mask, Connectivity::Full).unwrap();
    assert_eq!(full.sizes, [4, 2]);
    let big = face.remove_smaller_than(2);
    assert_eq!(big.count, 1);
    assert_eq!(big.labels.get(&[0, 0]), Some(0));
}

#[test]
fn region_growing_stays_connected() {
    let mask = picture(&["##.##"]);
    let grown = connected_threshold(&mask, &[vec![0, 0]], 1.0, 1.0, Connectivity::Face).unwrap();
    assert_eq!(grown.data(), [1, 1, 0, 0, 0]);
    assert!(connected_threshold(&mask, &[vec![9, 0]], 1.0, 1.0, Connectivity::Face).is_err());
}

#[test]
fn morphology() {
    let speck = picture(&[".....", ".....", "..#..", ".....", "....."]);
    let grown = dilate(&speck, 1, Shape::Box).unwrap();
    assert_eq!(grown.data().iter().filter(|&&v| v == 1).count(), 9);
    assert_eq!(erode(&grown, 1, Shape::Box).unwrap(), speck);
    assert!(
        opening(&speck, 1, Shape::Ball)
            .unwrap()
            .data()
            .iter()
            .all(|&v| v == 0)
    );
    let full = picture(&["###", "###"]);
    assert_eq!(
        erode(&full, 1, Shape::Ball).unwrap(),
        full,
        "the border is not eaten"
    );
    let gap = picture(&["##.##", "##.##", "##.##"]);
    assert_eq!(
        closing(&gap, 1, Shape::Box).unwrap(),
        picture(&["#####"; 3])
    );
}

#[test]
fn an_enormous_radius_is_an_error() {
    let speck = picture(&["...", ".#.", "..."]);
    for radius in [65, usize::MAX / 2, usize::MAX] {
        for operation in [dilate, erode, opening, closing] {
            let e = operation(&speck, radius, Shape::Ball).unwrap_err();
            assert!(e.to_string().contains("too large"), "{e}");
        }
    }
}

#[test]
fn holes_are_filled_only_when_enclosed() {
    let ring = picture(&["###.#", "#.#..", "###.."]);
    assert_eq!(
        fill_holes(&ring).unwrap(),
        picture(&["###.#", "###..", "###.."])
    );
}

#[test]
fn overlap_measures() {
    let a = picture(&["##.."]);
    let b = picture(&[".##."]);
    let o = label_overlap(&a, &b).unwrap()[&1];
    assert_eq!(o.dice(), 0.5);
    assert!((o.jaccard() - 1.0 / 3.0).abs() < 1e-12);
}
