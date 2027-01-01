//! Tests of `itk-fake`.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

use itk_fake::*;

#[test]
fn the_same_seed_gives_the_same_phantom() {
    let a = head_ct([24, 24, 12], 5.0, 7).unwrap();
    assert_eq!(a.image, head_ct([24, 24, 12], 5.0, 7).unwrap().image);
    assert_ne!(a.image, head_ct([24, 24, 12], 5.0, 8).unwrap().image);
}

#[test]
fn every_label_appears_and_has_its_value() {
    let p = chest_ct([64, 64, 32], 0.0, 0).unwrap();
    for (label, value) in [
        (labels::RIGHT_LUNG, -800),
        (labels::LEFT_LUNG, -800),
        (labels::HEART, 45),
        (labels::SPINE, 700),
        (labels::NODULE, 30),
    ] {
        let at: Vec<i16> = p
            .labels
            .data()
            .iter()
            .zip(p.image.data())
            .filter(|(l, _)| **l == label)
            .map(|(_, v)| *v)
            .collect();
        assert!(!at.is_empty(), "{label}");
        assert!(at.iter().all(|&v| v == value), "{label}");
    }
}

#[test]
fn what_cannot_be_made_is_an_error() {
    const HUGE: usize = 100_000;
    assert!(head_ct([HUGE; 3], 0.0, 0).is_err());
    assert!(chest_ct([1 << 32, 1, 1], 0.0, 0).is_err());
    assert!(shepp_logan([HUGE; 2]).is_err());
    assert!(sphere(&[HUGE; 2], 1.0, 1).is_err());
    assert!(checkerboard(&[1 << 32, 1], 2).is_err());
    for noise in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(head_ct([8, 8, 8], noise, 0).is_err(), "{noise}");
    }
}

#[test]
fn simple_patterns() {
    let s = shepp_logan([64, 64]).unwrap();
    assert_eq!(s.get(&[0, 0]), Some(0.0));
    assert_eq!(s.get(&[32, 3]), Some(1.0), "the skull rim");
    let disc = sphere(&[21, 21], 5.0, 9).unwrap();
    assert_eq!((disc.get(&[10, 10]), disc.get(&[0, 0])), (Some(9), Some(0)));
    assert_eq!(checkerboard(&[4, 4], 2).unwrap().get(&[2, 0]), Some(255));
    assert!(sphere(&[], 1.0, 1).is_err());
    assert!(head_ct([0, 1, 1], 0.0, 0).is_err());
}
