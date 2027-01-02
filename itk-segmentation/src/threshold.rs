use itk_core::{Image, Pixel, Result};
use itk_filter::statistics;

/// Otsu's threshold: the value that best separates two classes, trying the
/// edges of `bins` equal bins between the smallest and largest value. A constant
/// image returns that constant. NaN pixels are not counted.
///
/// For integer values with `max - min < bins`, each bin holds one value and the
/// split is the best there is. Of several equally good splits, the lowest is
/// taken. The number reported is a bin edge, so it can differ from that of ITK's
/// `OtsuThresholdImageFilter`.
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
    if bins == 0 || bins > 1 << 24 {
        return Err(itk_core::Error::invalid("histogram bins or range"));
    }
    let width = (stats.max - stats.min) / bins as f64;
    let edge = |k: usize| stats.min + k as f64 * width;
    // Each bin keeps the sum of its values, so that the class means are exact
    // rather than rounded to bin centres. A value on an edge belongs to the bin
    // below, which is where `otsu` puts it when that edge is the threshold.
    let mut counts = vec![0u64; bins];
    let mut sums = vec![0.0; bins];
    for v in image.data().iter().map(|v| v.to_f64()) {
        if v.is_nan() {
            continue;
        }
        // Saturates at zero, and `min` holds the top edge in the last bin.
        let mut bin = (((v - stats.min) / width).ceil() as usize)
            .saturating_sub(1)
            .min(bins - 1);
        // The division can land one bin away from where the edges say.
        if bin > 0 && v <= edge(bin) {
            bin -= 1;
        } else if bin + 1 < bins && v > edge(bin + 1) {
            bin += 1;
        }
        counts[bin] += 1;
        sums[bin] += v;
    }
    let total: f64 = counts.iter().map(|&c| c as f64).sum();
    let sum: f64 = sums.iter().sum();
    let (mut weight, mut partial, mut best) = (0.0, 0.0, -1.0);
    let (mut first, mut last) = (0, 0);
    for (k, &c) in counts.iter().enumerate() {
        weight += c as f64;
        partial += sums[k];
        if weight == 0.0 || weight >= total {
            continue;
        }
        let difference = partial / weight - (sum - partial) / (total - weight);
        let between = weight * (total - weight) * difference * difference;
        // Empty bins between two classes tie; take the middle of the tie.
        if between > best * (1.0 + 1e-12) {
            (best, first, last) = (between, k, k);
        } else if between >= best * (1.0 - 1e-12) && k == last + 1 {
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
