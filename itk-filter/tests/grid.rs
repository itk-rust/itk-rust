//! Tests of the `grid` filters of `itk-filter`. Expected values follow ITK 5.4.8;
//! `interop/grid.py` compares with ITK itself.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

use itk_core::interpolate::Interpolation;
use itk_core::{Geometry, Image, Pixel};
use itk_filter::*;

fn image<T: Pixel>(size: &[usize], data: Vec<T>) -> Image<T> {
    Image::new(Geometry::new(size).unwrap(), data).unwrap()
}

fn line(data: &[i16]) -> Image<i16> {
    image(&[data.len()], data.to_vec())
}

/// A 3 x 2 image turned a quarter, with unequal spacing.
fn turned() -> Image<i16> {
    let geometry = Geometry::new(&[3, 2])
        .unwrap()
        .with_spacing(&[2.0, 3.0])
        .unwrap()
        .with_origin(&[10.0, 20.0])
        .unwrap()
        .with_direction(&[0.0, -1.0, 1.0, 0.0])
        .unwrap();
    Image::new(geometry, vec![1, 2, 3, 4, 5, 6]).unwrap()
}

#[test]
fn flip_moves_the_grid() {
    let kept = flip_image(&turned(), &[true, false], false).unwrap();
    assert_eq!(kept.data(), [3, 2, 1, 6, 5, 4]);
    assert_eq!(kept.geometry().origin(), [10.0, 24.0]);
    assert_eq!(kept.geometry().direction(), [0.0, -1.0, -1.0, 0.0]);
    // ITK's default also mirrors the origin, one physical coordinate for each
    // flipped axis.
    let about = flip_image(&turned(), &[true, false], true).unwrap();
    assert_eq!(about.geometry().origin(), [-10.0, 24.0]);
    assert_eq!(
        about.geometry().direction(),
        turned().geometry().direction()
    );
    assert!(flip_image(&turned(), &[true], true).is_err());
}

#[test]
fn permute_and_shift() {
    let out = permute_axes(&turned(), &[1, 0]).unwrap();
    assert_eq!(out.data(), [1, 4, 2, 5, 3, 6]);
    assert_eq!(out.geometry().spacing(), [3.0, 2.0]);
    assert_eq!(out.geometry().direction(), [-1.0, 0.0, 0.0, 1.0]);
    assert!(permute_axes(&turned(), &[0, 0]).is_err());

    let shifted = cyclic_shift(&line(&[1, 2, 3, 4]), &[-7]).unwrap();
    assert_eq!(shifted.data(), [4, 1, 2, 3]);
    let shifted = cyclic_shift(&line(&[1, 2, 3, 4]), &[isize::MIN]).unwrap();
    assert_eq!(shifted.data(), [1, 2, 3, 4]);
}

#[test]
fn crop_keeps_positions() {
    let out = crop(&turned(), &[1, 0], &[0, 1]).unwrap();
    assert_eq!(out.data(), [2, 3]);
    assert_eq!(out.geometry().origin(), [10.0, 22.0]);
    assert!(crop(&turned(), &[2, 0], &[1, 0]).is_err());
    assert!(crop(&turned(), &[usize::MAX, 0], &[1, 0]).is_err());
}

#[test]
fn shrink_takes_the_central_pixels() {
    let ramp = line(&[0, 1, 2, 3, 4, 5, 6, 7]);
    let out = shrink(&ramp, &[3]).unwrap();
    assert_eq!(out.data(), [2, 5]);
    assert_eq!(out.geometry().origin(), [2.0]);
    assert_eq!(out.geometry().spacing(), [3.0]);
    let one = shrink(&ramp, &[usize::MAX]).unwrap();
    assert_eq!(
        (one.data(), one.geometry().origin()),
        (&[4][..], &[3.5][..])
    );
    assert!(shrink(&ramp, &[0]).is_err());
}

#[test]
fn expand_interpolates_between_outer_edges() {
    let small = line(&[0, 10, 25, 31]);
    let out = expand(&small, &[2], Interpolation::Linear).unwrap();
    // 2.5, 13.75, and the like round to nearest; ITK truncates them.
    assert_eq!(out.data(), [0, 3, 8, 14, 21, 27, 30, 31]);
    assert_eq!(out.geometry().origin(), [-0.25]);
    assert_eq!(out.geometry().spacing(), [0.5]);
    let nearest = expand(&small, &[2], Interpolation::Nearest).unwrap();
    assert_eq!(nearest.data(), [0, 0, 10, 10, 25, 25, 31, 31]);
    // Exactly half way in three dimensions: (2i + 1 - f) / 2f stays whole.
    let cube = image(&[2, 2, 2], vec![0u8, 0, 0, 0, 4, 4, 4, 4]);
    let out = expand(&cube, &[1, 1, 4], Interpolation::Linear).unwrap();
    assert_eq!(out.geometry().size(), [2, 2, 8]);
    assert_eq!(out.get(&[0, 0, 2]), Some(1));
    assert!(expand(&small, &[usize::MAX], Interpolation::Linear).is_err());
}

#[test]
fn change_information_centres() {
    let change = ChangeInformation {
        spacing: Some(&[1.0, 1.0]),
        center_image: true,
        ..ChangeInformation::default()
    };
    let out = change_information(&turned(), &change).unwrap();
    assert_eq!(out.geometry().origin(), [0.5, -1.0]);
    assert_eq!(out.data(), turned().data());
    assert!(
        change_information(
            &turned(),
            &ChangeInformation {
                spacing: Some(&[1.0]),
                ..ChangeInformation::default()
            }
        )
        .is_err()
    );
}

#[test]
fn orient_uses_itk_codes() {
    let cube = image(&[2, 2, 2], (0u8..8).collect());
    // RAI is ITK's name for the identity in LPS.
    assert_eq!(orient_image(&cube, "RAI").unwrap(), cube);
    let flipped = orient_image(&cube, "lai").unwrap();
    assert_eq!(flipped.data(), [1, 0, 3, 2, 5, 4, 7, 6]);
    assert_eq!(flipped.geometry().origin(), [1.0, 0.0, 0.0]);
    assert_eq!(flipped.geometry().direction_at(0, 0), -1.0);
    let turned = orient_image(&cube, "ASL").unwrap();
    assert_eq!(turned.get(&[0, 0, 0]), Some(5));
    // Back again is the start.
    assert_eq!(orient_image(&turned, "RAI").unwrap(), cube);
    for bad in ["RAS2", "RRI", "XAI", ""] {
        assert!(orient_image(&cube, bad).is_err(), "{bad}");
    }
    assert!(orient_image(&turned_2d(), "RAI").is_err());
}

fn turned_2d() -> Image<u8> {
    image(&[2, 2], vec![0; 4])
}

#[test]
fn warp_reads_the_moved_point() {
    let ramp = image(&[4], vec![0.0f32, 10.0, 20.0, 30.0]);
    let field = [image(&[4], vec![0.25f32, -0.5, 1.0, 0.75])];
    let out = warp(&ramp, &field, Interpolation::Linear, -1.0).unwrap();
    assert_eq!(out.data(), [2.5, 5.0, 30.0, -1.0]);
    assert!(warp(&ramp, &[] as &[Image<f32>], Interpolation::Linear, 0.0).is_err());
}

#[test]
fn padding() {
    let three = line(&[1, 2, 3]);
    let mirrored = mirror_pad(&three, &[5], &[4], 1.0).unwrap();
    assert_eq!(mirrored.data(), [2, 3, 3, 2, 1, 1, 2, 3, 3, 2, 1, 1]);
    assert_eq!(mirrored.geometry().origin(), [-5.0]);
    assert_eq!(
        wrap_pad(&three, &[4], &[2]).unwrap().data(),
        [3, 1, 2, 3, 1, 2, 3, 1, 2]
    );
    assert_eq!(
        zero_flux_neumann_pad(&three, &[2], &[1]).unwrap().data(),
        [1, 1, 1, 2, 3, 3]
    );
    // The decay does not advance through an even-numbered reflection.
    let ones = image(&[3], vec![1.0f32; 3]);
    let faded = mirror_pad(&ones, &[0], &[10], 0.5).unwrap();
    let steps: Vec<f32> = faded.data()[3..].iter().map(|v| -v.log2()).collect();
    assert_eq!(steps, [1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 4.0, 5.0, 6.0, 6.0]);
    assert!(mirror_pad(&three, &[1], &[1], f64::NAN).is_err());
    assert!(wrap_pad(&three, &[usize::MAX], &[1]).is_err());
    assert!(wrap_pad(&three, &[1 << 40], &[0]).is_err());
}

#[test]
fn tiling() {
    let a = image(&[2, 2], vec![1u8; 4]);
    let b = image(&[1, 3], vec![2u8; 3]);
    let c = image(&[3, 1], vec![3u8; 3]);
    let out = tile(&[&a, &b, &c], &[2, 0], 0).unwrap();
    assert_eq!(out.geometry().size(), [4, 4]);
    assert_eq!(out.data(), [1, 1, 0, 2, 1, 1, 0, 2, 0, 0, 0, 2, 3, 3, 3, 0]);
    // An empty column is one pixel wide; a new axis stacks.
    assert_eq!(tile(&[&a], &[2, 1], 0).unwrap().geometry().size(), [3, 2]);
    let stack = tile(&[&a, &a], &[1, 1, 0], 0).unwrap();
    assert_eq!(stack.geometry().size(), [2, 2, 2]);
    assert!(tile(&[&a, &b, &c], &[2, 1], 0).is_err());
    assert!(tile(&[&a], &[0, 1], 0).is_err());
    assert!(tile(&[&a], &[1], 0).is_err());
    assert!(tile::<u8>(&[], &[1, 1], 0).is_err());
    assert!(tile(&[&a], &[1 << 20, 1 << 20], 0).is_err());
}

#[test]
fn joining() {
    let first = turned();
    let second = first.map(|v| v + 10);
    let series = join_series(&[&first, &second], 2.5, 7.0).unwrap();
    assert_eq!(series.geometry().size(), [3, 2, 2]);
    assert_eq!(series.geometry().spacing(), [2.0, 3.0, 2.5]);
    assert_eq!(series.geometry().origin(), [10.0, 20.0, 7.0]);
    assert_eq!(series.get(&[1, 1, 1]), Some(15));
    let mixed = interleave(&[&first, &second]).unwrap();
    assert_eq!(mixed.geometry().size(), [2, 3, 2]);
    assert_eq!(&mixed.data()[..4], [1, 11, 2, 12]);
    assert_eq!(mixed.geometry().direction_at(2, 1), 1.0);
    assert!(join_series(&[&first, &line(&[1]).map(|v| v)], 1.0, 0.0).is_err());
    assert!(join_series(&[&first], 0.0, 0.0).is_err());
    assert!(interleave::<i16>(&[]).is_err());
    let four = image(&[1, 1, 1, 1], vec![0u8]);
    assert!(join_series(&[&four], 1.0, 0.0).is_err());

    let half = interpolate_images(&first, &second, 0.25).unwrap();
    assert_eq!(half.data(), [4, 5, 6, 7, 8, 9]);
    assert!(interpolate_images(&first, &second, 1.5).is_err());
}

#[test]
fn pasting() {
    let canvas = image(&[4, 3], vec![0u8; 12]);
    let source = image(&[3, 2], vec![1u8, 2, 3, 4, 5, 6]);
    // What falls outside the destination is dropped.
    let out = paste(&canvas, &source, &[0, 0], &[3, 2], &[-1, 2], &[]).unwrap();
    assert_eq!(out.data(), [0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 0, 0]);
    let far = paste(
        &canvas,
        &source,
        &[0, 0],
        &[3, 2],
        &[isize::MAX, isize::MIN],
        &[],
    );
    assert_eq!(far.unwrap(), canvas);
    assert!(paste(&canvas, &source, &[1, 0], &[3, 1], &[0, 0], &[]).is_err());

    // A line pasted down a column.
    let column = line(&[7, 8, 9]).map(|v| v as u8);
    let out = paste(&canvas, &column, &[0], &[3], &[2, 0], &[true, false]).unwrap();
    assert_eq!(out.data(), [0, 0, 7, 0, 0, 0, 8, 0, 0, 0, 9, 0]);
    assert!(paste(&canvas, &column, &[0], &[3], &[0, 0], &[true, true]).is_err());

    let filled = paste_constant(&canvas, 5, &[3, 9], &[2, 2]).unwrap();
    assert_eq!(filled.data(), [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 5]);
}

#[test]
fn slices_are_filtered_and_restacked() {
    let volume = image(&[2, 3, 4], (0u8..24).collect());
    for axis in 0..3 {
        let same = slice_by_slice(&volume, axis, |s| Ok(s.clone())).unwrap();
        assert_eq!(same, volume, "{axis}");
    }
    let mut k = 0;
    let numbered = slice_by_slice(&volume, 1, |slice| {
        k += 1;
        Ok(slice.map(|_| k))
    })
    .unwrap();
    assert_eq!(numbered.get(&[1, 2, 3]), Some(3u8));
    assert!(slice_by_slice(&volume, 3, |s| Ok(s.clone())).is_err());
    assert!(slice_by_slice(&volume, 0, |s| crop(s, &[1, 0], &[0, 0])).is_err());
}

#[test]
fn sources() {
    let grid = Geometry::new(&[5]).unwrap();
    let bell: Image<f64> = gaussian_image_source(&grid, &[2.0], &[2.0], 10.0, false).unwrap();
    assert!((bell.data()[0] - 10.0 * (-0.5f64).exp()).abs() < 1e-12);
    assert_eq!(bell.data()[2], 10.0);
    let unit: Image<f64> = gaussian_image_source(&grid, &[2.0], &[2.0], 1.0, true).unwrap();
    assert!((unit.data()[2] - 1.0 / (2.0 * std::f64::consts::TAU.sqrt())).abs() < 1e-12);
    assert!(gaussian_image_source::<u8>(&grid, &[0.0], &[0.0], 1.0, false).is_err());

    let wave: Image<f64> = gabor_image_source(&grid, &[1e9], &[2.0], 0.25, false).unwrap();
    assert!((wave.data()[0] + 1.0).abs() < 1e-9 && (wave.data()[2] - 1.0).abs() < 1e-9);
    let odd: Image<f64> = gabor_image_source(&grid, &[1e9], &[2.0], 0.25, true).unwrap();
    assert!((odd.data()[3] - 1.0).abs() < 1e-9);

    let settings = GridSource {
        sigma: &[0.5],
        grid_spacing: &[4.0],
        grid_offset: &[0.0],
        scale: 1.0,
        which_dimensions: &[true],
    };
    let ten = Geometry::new(&[10]).unwrap();
    let lines: Image<f64> = grid_image_source(&ten, &settings).unwrap();
    // Values from ITK 5.4.8.
    assert!((lines.data()[1] - 0.864_664_7).abs() < 1e-7);
    assert!((lines.data()[2] - 0.999_329_1).abs() < 1e-7);
    assert_eq!(lines.data()[4], 0.0);
    let tiny = GridSource {
        grid_spacing: &[1e-300],
        ..settings
    };
    assert!(grid_image_source::<f64>(&ten, &tiny).is_err());
    let unseen = GridSource {
        sigma: &[1e-9],
        grid_offset: &[0.5],
        ..settings
    };
    assert!(grid_image_source::<f64>(&ten, &unseen).is_err());

    let points: Vec<Image<i16>> = physical_point_image_source(turned().geometry()).unwrap();
    assert_eq!(points[0].data(), [10, 10, 10, 7, 7, 7]);
    assert_eq!(points[1].data(), [20, 22, 24, 20, 22, 24]);
}

#[test]
fn contours_of_labels() {
    let blob = image(
        &[5, 5],
        vec![
            1u8, 1, 1, 0, 0, //
            1, 1, 1, 0, 0, //
            1, 1, 1, 0, 0, //
            0, 0, 0, 0, 0, //
            2, 2, 0, 0, 0,
        ],
    );
    let outline = label_contour(&blob, 0, false).unwrap();
    assert_eq!(outline.get(&[0, 0]), Some(0));
    assert_eq!(outline.get(&[2, 0]), Some(1));
    assert_eq!(outline.get(&[1, 1]), Some(0));
    // Only the corner of the block touches the background diagonally.
    assert_eq!(outline.get(&[2, 2]), Some(1));
    assert_eq!(outline.get(&[0, 4]), Some(2));
    let binary = binary_contour(&blob, 1, 9, false).unwrap();
    assert_eq!(binary.get(&[0, 0]), Some(9));
    assert_eq!(binary.get(&[2, 1]), Some(1));
    assert_eq!(binary.get(&[0, 4]), Some(2));

    let changed = change_label(&blob, &[(1, 2), (2, 1), (0, 5), (0, 7)]).unwrap();
    assert_eq!(changed.get(&[0, 0]), Some(2));
    assert_eq!(changed.get(&[0, 4]), Some(1));
    assert_eq!(changed.get(&[4, 4]), Some(7));
}

#[test]
fn iso_contours() {
    let dot = image(
        &[3, 3],
        vec![0.0f32, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0],
    );
    let around = contour_extractor_2d(&dot, 5.0, false, false).unwrap();
    assert_eq!(
        around,
        [vec![
            [1.0, 1.5],
            [0.5, 1.0],
            [1.0, 0.5],
            [1.5, 1.0],
            [1.0, 1.5]
        ]]
    );
    let reversed = contour_extractor_2d(&dot, 5.0, true, false).unwrap();
    assert!(reversed[0].iter().eq(around[0].iter().rev()));
    assert!(
        contour_extractor_2d(&dot, 10.0, false, false)
            .unwrap()
            .is_empty()
    );
    // Two pixels that touch at a corner, apart or joined.
    let saddle = image(&[2, 2], vec![10u8, 0, 0, 10]);
    assert_eq!(
        contour_extractor_2d(&saddle, 5.0, false, false).unwrap(),
        [[[0.5, 0.0], [0.0, 0.5]], [[0.5, 1.0], [1.0, 0.5]]]
    );
    assert_eq!(
        contour_extractor_2d(&saddle, 5.0, false, true).unwrap(),
        [[[0.5, 0.0], [1.0, 0.5]], [[0.5, 1.0], [0.0, 0.5]]]
    );
    let nan = image(&[2, 2], vec![f32::NAN; 4]);
    assert!(contour_extractor_2d(&nan, 0.0, false, false).is_err());
    assert!(
        contour_extractor_2d(&image(&[1, 4], vec![0u8; 4]), 0.5, false, false)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn label_colours() {
    let labels = image(&[4], vec![0u16, 1, 30, 31]);
    let [r, g, b] = label_to_rgb(&labels, 0, [0; 3]).unwrap();
    assert_eq!(r.data(), [0, 0, 255, 0]);
    assert_eq!(g.data(), [0, 205, 0, 205]);
    assert_eq!(b.data(), [0, 0, 0, 0]);

    let grey = image(&[4], vec![100u8, 100, 101, 200]);
    let [r, g, b] = label_overlay(&grey, &labels, 0.5, 0).unwrap();
    assert_eq!(r.data(), [100, 50, 178, 100]);
    // 152.5 rounds up; ITK truncates it.
    assert_eq!(g.data(), [100, 153, 51, 203]);
    assert_eq!(b.data(), [100, 50, 51, 100]);

    assert!(label_overlay(&grey, &labels, 2.0, 0).is_err());
    assert!(label_to_rgb(&grey.cast::<f32>(), 0.0, [0; 3]).is_err());
    // A negative label picks a colour as ITK does.
    let [r, ..] = label_to_rgb(&labels.map(|_| -1i16), 0, [0; 3]).unwrap();
    assert!(r.data().iter().all(|&v| v == 191));
}
