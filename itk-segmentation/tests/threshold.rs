//! Automatic thresholds. Agreement with ITK is checked by
//! `interop/threshold.py`; these tests need no ITK.

use itk_core::{Geometry, Image};
use itk_segmentation::{
    Histogram, HistogramThresholdOptions, ThresholdMethod, histogram_threshold,
};

type Result = std::result::Result<(), itk_core::Error>;

/// Two well separated clusters of values around 40 and 200.
fn bimodal() -> std::result::Result<Image<u8>, itk_core::Error> {
    Image::from_fn(Geometry::new(&[64, 64])?, |i| {
        let spread = ((i[0] * 7 + i[1] * 3) % 11) as u8 + ((i[0] + i[1] * 5) % 7) as u8;
        if i[0] < 40 { 32 + spread } else { 192 + spread }
    })
}

#[test]
fn every_method_separates_two_clusters() -> Result {
    let image = bimodal()?;
    for method in ThresholdMethod::ALL {
        let (mask, threshold) = histogram_threshold(&image, method, &Default::default())?;
        // As ITK does, IsoData stops at the first value of the upper cluster.
        let highest = match method {
            ThresholdMethod::IsoData => 192.0,
            _ => 191.0,
        };
        assert!(
            (32.0..=highest).contains(&threshold),
            "{method:?} {threshold}"
        );
        for (&v, &m) in image.data().iter().zip(mask.data()) {
            assert_eq!(m, if f64::from(v) <= threshold { 255 } else { 0 });
        }
    }
    Ok(())
}

#[test]
fn mask_values_and_histogram_range_are_settable() -> Result {
    let image: Image<i16> = bimodal()?.map(|v| i16::from(v) - 120);
    let options = HistogramThresholdOptions {
        bins: 64,
        auto_minimum_maximum: Some(false),
        inside_value: 1,
        outside_value: 2,
    };
    let (mask, _) = histogram_threshold(&image, ThresholdMethod::Yen, &options)?;
    assert!(mask.data().iter().all(|&m| m == 1 || m == 2));
    Ok(())
}

#[test]
fn a_constant_image_does_not_fail_where_a_threshold_exists() -> Result {
    let image = Image::filled(Geometry::new(&[8, 8])?, 7.5f32)?;
    for method in ThresholdMethod::ALL {
        let result = histogram_threshold(&image, method, &Default::default());
        match method {
            ThresholdMethod::Intermodes => assert!(result.is_err()),
            _ => assert_eq!(result?.1, 7.5, "{method:?}"),
        }
    }
    Ok(())
}

#[test]
fn the_range_ends_a_little_past_the_largest_value() -> Result {
    let image = Image::new(Geometry::new(&[4])?, vec![0.0f64, 1.0, 2.0, 4.0])?;
    let histogram = Histogram::from_image(&image, 4, true)?;
    // The range is 0 to 4.01, so 1 shares the first bin with 0.
    assert_eq!(histogram.counts(), [2, 1, 0, 1]);
    let exact = Histogram::new(vec![1, 1], 0.0, 2.0)?;
    assert_eq!((exact.measurement(0), exact.measurement(1)), (0.5, 1.5));
    Ok(())
}

#[test]
fn what_cannot_be_histogrammed_is_refused() -> Result {
    let geometry = Geometry::new(&[2])?;
    let nan = Image::new(geometry.clone(), vec![0.0f32, f32::NAN])?;
    let floats = Image::new(geometry, vec![0.0f32, 1.0])?;
    let method = ThresholdMethod::Otsu;
    assert!(histogram_threshold(&nan, method, &Default::default()).is_err());
    for options in [
        HistogramThresholdOptions {
            bins: 0,
            ..Default::default()
        },
        HistogramThresholdOptions {
            bins: 1 << 20,
            ..Default::default()
        },
        HistogramThresholdOptions {
            auto_minimum_maximum: Some(false),
            ..Default::default()
        },
    ] {
        assert!(histogram_threshold(&floats, method, &options).is_err());
    }
    assert!(Histogram::new(vec![0, 0], 0.0, 1.0).is_err());
    assert!(Histogram::new(vec![1], 1.0, 0.0).is_err());
    Ok(())
}
