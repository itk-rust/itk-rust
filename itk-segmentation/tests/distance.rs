//! Distance maps, label maps, fast marching, Fourier transforms, convolution,
//! and deconvolution. The comparison with ITK is `interop/distance.py`.

use itk_core::{Geometry, Image, Result};
use itk_segmentation::*;

fn image<T: itk_core::Pixel>(size: &[usize], f: impl FnMut([usize; 4]) -> T) -> Result<Image<T>> {
    Image::from_fn(Geometry::new(size)?, f)
}

/// A repeatable scatter of values from 0 to 1.
fn noise(i: [usize; 4]) -> f64 {
    let n = i[0] * 7919 + i[1] * 104_729 + i[2] * 1_299_709 + 17;
    ((n * n + 3 * n) % 100_003) as f64 / 100_003.0
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

#[test]
fn distances_are_exact_for_anisotropic_spacing() -> Result<()> {
    // Wide enough for more than one chunk of the parallel passes.
    let size = [90, 70];
    let geometry = Geometry::new(&size)?.with_spacing(&[0.7, 2.3])?;
    let mask = Image::from_fn(geometry, |i| u8::from(noise(i) < 0.01))?;
    let map = danielsson_distance_map(&mask, DistanceMapOptions::default())?;
    let g = mask.geometry();
    let sites: Vec<_> = (0..g.len())
        .filter(|&p| mask.data()[p] != 0)
        .map(|p| g.point_of(p))
        .collect();
    for p in 0..g.len() {
        let here = g.point_of(p);
        let nearest = sites
            .iter()
            .map(|s| (s[0] - here[0]).hypot(s[1] - here[1]))
            .fold(f64::INFINITY, f64::min);
        assert!((f64::from(map.distance.data()[p]) - nearest).abs() < 1e-4);
    }
    Ok(())
}

#[test]
fn signed_maurer_measures_to_the_inner_boundary() -> Result<()> {
    let geometry = Geometry::new(&[9, 7])?.with_spacing(&[2.0, 3.0])?;
    let mask = Image::from_fn(geometry, |i| {
        u8::from((2..7).contains(&i[0]) && (1..6).contains(&i[1]))
    })?;
    let map = signed_maurer_distance_map(&mask, DistanceMapOptions::default())?;
    assert_eq!(map.get(&[2, 1]), Some(0.0));
    assert_eq!(map.get(&[4, 3]), Some(-4.0));
    assert_eq!(map.get(&[0, 3]), Some(4.0));
    assert_eq!(map.get(&[4, 0]), Some(3.0));
    let empty = image(&[3, 3], |_| 0u8)?;
    let map = signed_maurer_distance_map(&empty, DistanceMapOptions::default())?;
    assert!(map.data().iter().all(|&v| v == f32::MAX.sqrt()));
    Ok(())
}

#[test]
fn sheared_axes_are_refused() -> Result<()> {
    let geometry = Geometry::new(&[4, 4])?.with_direction(&[1.0, 0.5, 0.0, 1.0])?;
    let mask = Image::from_fn(geometry, |i| u8::from(i[0] == 1))?;
    let options = DistanceMapOptions::default();
    assert!(signed_maurer_distance_map(&mask, options).is_err());
    let in_pixels = DistanceMapOptions {
        use_image_spacing: false,
        ..options
    };
    assert!(signed_maurer_distance_map(&mask, in_pixels).is_ok());
    Ok(())
}

#[test]
fn hausdorff_and_contour_distances_of_shifted_squares() -> Result<()> {
    let square = |left: usize| {
        image(&[12, 8], move |i| {
            u8::from((left..left + 4).contains(&i[0]) && (2..6).contains(&i[1]))
        })
    };
    let (a, b) = (square(1)?, square(4)?);
    let h = hausdorff_distance(&a, &b, true)?;
    assert!(close(h.distance, 3.0));
    assert!(contour_mean_distance(&a, &a, true)? == 0.0);
    assert!(hausdorff_distance(&a, &image(&[12, 8], |_| 0u8)?, true).is_err());
    Ok(())
}

#[test]
fn shape_of_a_rectangle() -> Result<()> {
    let geometry = Geometry::new(&[8, 6])?.with_spacing(&[2.0, 3.0])?;
    let labels = Image::from_fn(geometry, |i| {
        u8::from((1..5).contains(&i[0]) && i[1] < 2) * 7
    })?;
    let options = LabelStatisticsOptions {
        compute_feret_diameter: true,
        bins: None,
    };
    let s = &label_shape_statistics(&labels, options)?[&7];
    assert_eq!(s.number_of_pixels, 8);
    assert!(close(s.physical_size, 48.0));
    assert_eq!(s.centroid, [5.0, 1.5]);
    assert_eq!(s.bounding_box_index, [1, 0]);
    assert_eq!(s.bounding_box_size, [4, 2]);
    assert_eq!(s.number_of_pixels_on_border, 4);
    assert!(close(s.perimeter_on_border, 8.0));
    assert!(close(s.principal_moments[0], 2.25));
    assert!(close(s.principal_moments[1], 5.0));
    assert_eq!(s.feret_diameter, Some(45f64.sqrt()));
    let fraction = labels.map(|v| f32::from(v) / 2.0);
    assert!(label_shape_statistics(&fraction, options).is_err());
    Ok(())
}

#[test]
fn intensity_statistics_and_attribute_filters() -> Result<()> {
    let labels = image(&[10], |i| [1, 1, 1, 0, 2, 2, 0, 3, 3, 3][i[0]] as u8)?;
    let feature = image(&[10], |i| [1, 2, 6, 0, 9, 9, 0, 4, 4, 5][i[0]] as i16)?;
    let s = label_intensity_statistics(&labels, &feature, LabelStatisticsOptions::default())?;
    let first = &s[&1].intensity;
    assert_eq!(
        (first.minimum, first.maximum, first.median),
        (1.0, 6.0, 2.0)
    );
    assert!(close(first.mean, 3.0) && close(first.variance, 7.0));
    assert!(close(first.center_of_gravity[0], 14.0 / 9.0));
    let kept = label_shape_keep_n_objects(&labels, 2, ShapeAttribute::NumberOfPixels, false)?;
    assert_eq!(kept.data(), [1, 1, 1, 0, 0, 0, 0, 3, 3, 3]);
    let ranked = statistics_relabel(&labels, &feature, StatisticsAttribute::Mean, false)?;
    assert_eq!(ranked.data(), [3, 3, 3, 0, 1, 1, 0, 2, 2, 2]);
    assert_eq!(auto_crop_labels(&kept, &[0])?.geometry().size(), [10]);
    assert_eq!(
        relabel_labels(&kept)?.data(),
        [1, 1, 1, 0, 0, 0, 0, 2, 2, 2]
    );
    Ok(())
}

#[test]
fn fast_marching_in_a_line_is_distance_over_speed() -> Result<()> {
    let geometry = Geometry::new(&[6, 1])?.with_spacing(&[0.5, 1.0])?;
    let speed = Image::filled(geometry, 2.0f32)?;
    let seed = [Seed {
        index: vec![0, 0],
        value: 1.0,
    }];
    let times = fast_marching(&speed, &seed, &[], FastMarchingOptions::default())?;
    assert_eq!(times.data(), [1.0, 1.25, 1.5, 1.75, 2.0, 2.25]);
    let stopped = FastMarchingOptions {
        stopping_value: 1.5,
        ..Default::default()
    };
    let times = fast_marching(&speed, &seed, &[], stopped)?;
    assert_eq!(times.data()[3..], [1.75, UNREACHED, UNREACHED]);
    let (_, values) = fast_marching_extension(
        &speed,
        &seed,
        &[5.0],
        &[],
        &[],
        FastMarchingOptions::default(),
    )?;
    assert!(values.data().iter().all(|&v| v == 5.0));
    Ok(())
}

#[test]
fn transforms_of_any_length_match_the_sum_and_invert() -> Result<()> {
    for n in [1, 2, 7, 12, 97, 5000] {
        let line = image(&[n, 1], noise)?;
        let spectrum = forward_fft(&line)?;
        for k in [0, n / 3, n - 1] {
            let (mut re, mut im) = (0.0, 0.0);
            for (j, x) in line.data().iter().enumerate() {
                let angle = -2.0 * std::f64::consts::PI * ((k * j) % n) as f64 / n as f64;
                re += x * angle.cos();
                im += x * angle.sin();
            }
            assert!((spectrum.real.data()[k] - re).abs() < 1e-8, "{n}");
            assert!((spectrum.imaginary.data()[k] - im).abs() < 1e-8, "{n}");
        }
        let back = inverse_fft(&spectrum)?;
        for (a, b) in back.data().iter().zip(line.data()) {
            assert!((a - b).abs() < 1e-9);
        }
    }
    let volume = image(&[5, 6, 7], noise)?;
    let half = real_to_half_hermitian_forward_fft(&volume)?;
    let back = half_hermitian_to_real_inverse_fft(&half, true)?;
    for (a, b) in back.data().iter().zip(volume.data()) {
        assert!((a - b).abs() < 1e-9);
    }
    assert_eq!(
        fft_shift(&fft_shift(&volume, false)?, true)?.data(),
        volume.data()
    );
    Ok(())
}

#[test]
fn convolution_agrees_with_its_fourier_form() -> Result<()> {
    let picture = image(&[19, 13], noise)?;
    let kernel = image(&[4, 5], |i| noise(i) - 0.3)?;
    for boundary in [
        Boundary::ZeroFluxNeumann,
        Boundary::Constant(0.5),
        Boundary::Periodic,
    ] {
        for valid in [false, true] {
            let options = ConvolutionOptions {
                normalize: false,
                boundary,
                valid,
            };
            let direct = convolution(&picture, &kernel, options)?;
            let fourier = fft_convolution(&picture, &kernel, options)?;
            assert_eq!(direct.geometry(), fourier.geometry());
            for (a, b) in direct.data().iter().zip(fourier.data()) {
                assert!((a - b).abs() < 1e-9);
            }
        }
    }
    Ok(())
}

#[test]
fn correlation_finds_a_template() -> Result<()> {
    let fixed = image(&[16, 12], noise)?;
    let moving = itk_filter::region_of_interest(&fixed, &[5, 4], &[4, 3])?;
    let moving = Image::new(Geometry::new(&[4, 3])?, moving.into_data())?;
    let map = fft_normalized_correlation(&fixed, &moving, CorrelationOptions::default())?;
    assert_eq!(map.geometry().size(), [19, 14]);
    assert!((map.get(&[8, 6]).unwrap_or(0.0) - 1.0).abs() < 1e-9);
    assert_eq!(map.get(&[0, 0]), Some(0.0));
    Ok(())
}

#[test]
fn deconvolution_recovers_a_blurred_image() -> Result<()> {
    // Periodic in sizes that need no padding, so the inverse is exact.
    let sharp = image(&[16, 16], |i| 1.0 + noise(i))?;
    let kernel = image(&[3, 3], |i| if i == [1, 1, 0, 0] { 12.0 } else { 0.5 })?;
    let options = DeconvolutionOptions {
        normalize: true,
        boundary: Boundary::Periodic,
    };
    let blurred = fft_convolution(
        &sharp,
        &kernel,
        ConvolutionOptions {
            normalize: true,
            boundary: Boundary::Periodic,
            valid: false,
        },
    )?;
    let error = |found: &Image<f64>| {
        found
            .data()
            .iter()
            .zip(sharp.data())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    };
    let padded = inverse_deconvolution(&blurred, &kernel, 1e-4, options)?;
    assert!(error(&padded) < 0.2);
    for found in [
        landweber_deconvolution(&blurred, &kernel, 1.0, 100, options)?,
        projected_landweber_deconvolution(&blurred, &kernel, 1.0, 100, options)?,
        richardson_lucy_deconvolution(&blurred, &kernel, 200, options)?,
        tikhonov_deconvolution(&blurred, &kernel, 0.0, 1e-4, options)?,
        wiener_deconvolution(&blurred, &kernel, 0.0, 1e-4, options)?,
    ] {
        assert!(error(&found) < error(&blurred));
    }
    assert!(inverse_deconvolution(&blurred, &kernel, -1.0, options).is_err());
    Ok(())
}
