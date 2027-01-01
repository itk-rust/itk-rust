use itk_core::{Image, Pixel, Result};
use itk_filter::{histogram, statistics};

/// Otsu's threshold: the value that best separates two classes of a histogram
/// with `bins` bins. A constant image returns that constant.
///
/// # Errors
///
/// If `bins` is zero or too large, or the values are not finite.
pub fn otsu_threshold<T: Pixel>(image: &Image<T>, bins: usize) -> Result<f64> {
    let stats = statistics(image);
    if stats.max <= stats.min {
        return Ok(stats.min);
    }
    if !(stats.max - stats.min).is_finite() {
        return Err(itk_core::Error::invalid(
            "the image holds infinite values, so it has no histogram",
        ));
    }
    let counts = histogram(image, bins, stats.min, stats.max)?;
    let width = (stats.max - stats.min) / bins as f64;
    let centre = |k: usize| stats.min + (k as f64 + 0.5) * width;
    let total: f64 = counts.iter().map(|&c| c as f64).sum();
    let sum: f64 = counts
        .iter()
        .enumerate()
        .map(|(k, &c)| centre(k) * c as f64)
        .sum();
    let (mut weight, mut partial, mut best) = (0.0, 0.0, -1.0);
    let (mut first, mut last) = (0, 0);
    for (k, &c) in counts.iter().enumerate() {
        weight += c as f64;
        partial += centre(k) * c as f64;
        if weight == 0.0 || weight >= total {
            continue;
        }
        let difference = partial / weight - (sum - partial) / (total - weight);
        let between = weight * (total - weight) * difference * difference;
        // Empty bins between two classes tie; take the middle of the tie.
        if between > best * (1.0 + 1e-12) {
            (best, first, last) = (between, k, k);
        } else if between >= best * (1.0 - 1e-12) {
            last = k;
        }
    }
    Ok(stats.min + ((first + last) as f64 / 2.0 + 1.0) * width)
}

/// A mask of the pixels brighter than Otsu's threshold, and the threshold.
///
/// ITK's `OtsuThresholdImageFilter` marks the darker class by default; this
/// marks the brighter one.
///
/// # Errors
///
/// As [`otsu_threshold`].
pub fn otsu<T: Pixel>(image: &Image<T>, bins: usize) -> Result<(Image<u8>, f64)> {
    let threshold = otsu_threshold(image, bins)?;
    Ok((image.map(|v| u8::from(v.to_f64() > threshold)), threshold))
}
