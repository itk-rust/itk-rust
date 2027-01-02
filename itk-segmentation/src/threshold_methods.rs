//! The automatic threshold methods, and the filter that applies one to an image.

use itk_core::{Error, Image, Pixel, PixelType, Result};
use itk_filter::for_each_chunk;

use crate::threshold_histogram::Histogram;

/// How to choose a threshold from a histogram, after the ITK filter of the same
/// name.
///
/// Where several thresholds divide the pixels in exactly the same way (they
/// differ only in which empty bins lie below), the lowest is taken; in
/// `Otsu`, `RenyiEntropy` and `Shanbhag` ITK's choice among them can depend on
/// rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThresholdMethod {
    /// Least fuzziness (Huang and Wang, 1995); `HuangThresholdImageFilter`.
    ///
    /// The class means and the distances from them are counted in bins, so the
    /// result does not depend on the units of the pixels. This is what ITK does
    /// for `u8` images with its default settings. For other histograms ITK 5.4.8 rounds the means to
    /// whole intensity units and leaves the first bin out of them, and so can
    /// give a different threshold.
    Huang,
    /// Halfway between the two peaks of the histogram, smoothed until only two
    /// remain (Prewitt and Mendelsohn, 1966); `IntermodesThresholdImageFilter`
    /// with its default, `UseInterMode`. It fails, as ITK does, if 10000
    /// smoothings do not leave two peaks.
    Intermodes,
    /// Halfway between the means of the classes it makes (Ridler and Calvard,
    /// 1978); `IsoDataThresholdImageFilter`. The first bin at or above the
    /// midpoint of its two class means; the mean of all pixels if there is none.
    /// As in ITK, between well separated clusters this can be the first bin of
    /// the upper one, which then counts as part of the lower class.
    IsoData,
    /// Kapur, Sahoo and Wong's maximum entropy (1985);
    /// `MaximumEntropyThresholdImageFilter`. As ITK 5.4.8 does, a later bin is
    /// taken only if it raises the entropy by more than 1e-5, which can stop a
    /// bin or so short of the true maximum.
    MaximumEntropy,
    /// Preserves the first three moments (Tsai, 1985);
    /// `MomentsThresholdImageFilter`.
    ///
    /// The moments are taken over bin numbers, which is the same in exact
    /// arithmetic as ITK's use of intensities and better conditioned. When only
    /// two bins are occupied the two are a rounding error apart, and ITK can
    /// choose the other.
    Moments,
    /// Otsu's largest variance between classes (1979), as
    /// `OtsuThresholdImageFilter` with its defaults reports it: the upper edge
    /// of a bin. [`crate::otsu`] is the more precise choice when ITK's number is
    /// not needed.
    Otsu,
    /// Sahoo, Wilkins and Yeager's combination of Renyi entropies (1997);
    /// `RenyiEntropyThresholdImageFilter`. The combination is rounded down as
    /// in exact arithmetic: when the three entropies agree on a bin, ITK 5.4.8
    /// can lose a rounding error there and report the bin below. With one
    /// occupied bin ITK does not return; this gives the first bin.
    RenyiEntropy,
    /// Shanbhag's fuzzy membership measure (1994);
    /// `ShanbhagThresholdImageFilter`.
    Shanbhag,
    /// Yen, Chang and Chang's maximum correlation (1995);
    /// `YenThresholdImageFilter`.
    Yen,
}

impl ThresholdMethod {
    /// Every method.
    pub const ALL: [Self; 9] = [
        Self::Huang,
        Self::Intermodes,
        Self::IsoData,
        Self::MaximumEntropy,
        Self::Moments,
        Self::Otsu,
        Self::RenyiEntropy,
        Self::Shanbhag,
        Self::Yen,
    ];

    /// The name, such as `maximum-entropy`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Huang => "huang",
            Self::Intermodes => "intermodes",
            Self::IsoData => "iso-data",
            Self::MaximumEntropy => "maximum-entropy",
            Self::Moments => "moments",
            Self::Otsu => "otsu",
            Self::RenyiEntropy => "renyi-entropy",
            Self::Shanbhag => "shanbhag",
            Self::Yen => "yen",
        }
    }

    /// The threshold of a histogram: values at or below it form the lower
    /// class. This is what ITK's `...ThresholdCalculator` returns.
    ///
    /// # Errors
    ///
    /// Only [`Intermodes`](Self::Intermodes) can fail, if the histogram cannot
    /// be smoothed to two peaks.
    pub fn threshold(self, histogram: &Histogram) -> Result<f64> {
        let h = histogram;
        Ok(match self {
            Self::Huang => h.measurement(huang(h)),
            Self::Intermodes => h.measurement(intermodes(h)?),
            Self::IsoData => iso_data(h),
            Self::MaximumEntropy => h.measurement(maximum_entropy(h)),
            Self::Moments => h.measurement(moments(h)),
            Self::Otsu => h.bin_max(otsu_bin(h)),
            Self::RenyiEntropy => h.measurement(renyi(h)),
            Self::Shanbhag => h.measurement(shanbhag(h)),
            Self::Yen => h.measurement(yen(h)),
        })
    }
}

/// The settings of [`histogram_threshold`], with ITK's defaults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistogramThresholdOptions {
    /// The number of histogram bins; 256.
    pub bins: usize,
    /// Whether the histogram runs from the smallest pixel to the largest, rather
    /// than over the whole pixel type. `None`, the default, means yes, except
    /// for 8-bit pixels.
    pub auto_minimum_maximum: Option<bool>,
    /// The mask value at or below the threshold; 255.
    pub inside_value: u8,
    /// The mask value above the threshold; 0.
    pub outside_value: u8,
}

impl Default for HistogramThresholdOptions {
    fn default() -> Self {
        Self {
            bins: 256,
            auto_minimum_maximum: None,
            inside_value: 255,
            outside_value: 0,
        }
    }
}

/// Splits an image at an automatically chosen threshold, after ITK's
/// `HistogramThresholdImageFilter` and its subclasses. Returns the mask and the
/// threshold.
///
/// As in ITK, the threshold is the calculator's value converted to the pixel
/// type (cut towards zero for integers), and pixels **at or below** it get
/// `inside_value`. This is the opposite of [`crate::otsu`], which marks the
/// brighter class; swap the two values for that.
///
/// ITK's mask input is not offered.
///
/// # Errors
///
/// As [`Histogram::from_image`] and [`ThresholdMethod::threshold`].
pub fn histogram_threshold<T: Pixel>(
    image: &Image<T>,
    method: ThresholdMethod,
    options: &HistogramThresholdOptions,
) -> Result<(Image<u8>, f64)> {
    let auto = options
        .auto_minimum_maximum
        .unwrap_or(!matches!(T::TYPE, PixelType::U8 | PixelType::I8));
    let histogram = Histogram::from_image(image, options.bins, auto)?;
    let value = method.threshold(&histogram)?;
    let threshold = match T::TYPE {
        PixelType::F32 | PixelType::F64 => T::from_f64(value),
        _ => T::from_f64(value.trunc()),
    }
    .to_f64();
    let mut mask = Image::filled(image.geometry().clone(), options.outside_value)?;
    let pixels = image.data();
    for_each_chunk(mask.data_mut(), |start, chunk| {
        for (out, v) in chunk.iter_mut().zip(&pixels[start..]) {
            if v.to_f64() <= threshold {
                *out = options.inside_value;
            }
        }
    });
    Ok((mask, threshold))
}

/// The first and last occupied bins.
fn occupied(h: &Histogram) -> (usize, usize) {
    let counts = h.counts();
    let first = counts.iter().position(|&c| c > 0).unwrap_or(0);
    let last = counts.iter().rposition(|&c| c > 0).unwrap_or(0);
    (first, last)
}

fn huang(h: &Histogram) -> usize {
    let counts = h.counts();
    let (first, last) = occupied(h);
    if first == last {
        // ITK reports the first bin here, whichever bin is occupied.
        return 0;
    }
    let width = (last - first) as f64;
    // The fuzzy entropy of a pixel `d` bins from the mean of its class.
    let entropy: Vec<f64> = (0..=last - first)
        .map(|d| {
            if d == 0 {
                return 0.0;
            }
            let mu = 1.0 / (1.0 + d as f64 / width);
            -mu * mu.ln() - (1.0 - mu) * (1.0 - mu).ln()
        })
        .collect();
    // The bin nearest a class mean, from exact integer sums.
    let mean = |sum: u128, count: u128| ((2 * sum + count) / (2 * count)) as usize;
    let moment = |(i, &c): (usize, &u64)| i as u128 * u128::from(c);
    let total: u128 = counts.iter().map(|&c| u128::from(c)).sum();
    let total_moment: u128 = counts.iter().enumerate().map(moment).sum();
    let (mut count, mut sum) = (0u128, 0u128);
    let (mut best, mut threshold) = (f64::INFINITY, first);
    for t in first..last {
        count += u128::from(counts[t]);
        sum += t as u128 * u128::from(counts[t]);
        let lower = mean(sum, count);
        let upper = mean(total_moment - sum, total - count);
        let mut fuzziness = 0.0;
        for i in first..=t {
            fuzziness += entropy[i.abs_diff(lower)] * counts[i] as f64;
        }
        for i in t + 1..=last {
            fuzziness += entropy[i.abs_diff(upper)] * counts[i] as f64;
        }
        if fuzziness < best {
            (best, threshold) = (fuzziness, t);
        }
    }
    threshold
}

fn intermodes(h: &Histogram) -> Result<usize> {
    let mut smooth: Vec<f64> = h.counts().iter().map(|&c| c as f64).collect();
    let n = smooth.len();
    let peak = |v: &[f64], i: usize| v[i - 1] < v[i] && v[i + 1] < v[i];
    let two_peaks = |v: &[f64]| {
        (1..v.len().saturating_sub(1))
            .filter(|&i| peak(v, i))
            .count()
            == 2
    };
    let mut iterations = 0;
    while !two_peaks(&smooth) {
        // A three-bin running mean, with nothing beyond the ends.
        let mut previous = 0.0;
        for i in 0..n {
            let current = smooth[i];
            let next = smooth.get(i + 1).copied().unwrap_or(0.0);
            smooth[i] = (previous + current + next) / 3.0;
            previous = current;
        }
        iterations += 1;
        if iterations > 10_000 || n < 5 {
            return Err(Error::invalid(
                "the histogram cannot be smoothed to two peaks",
            ));
        }
    }
    let peaks: usize = (1..n - 1).filter(|&i| peak(&smooth, i)).sum();
    Ok(peaks / 2)
}

fn iso_data(h: &Histogram) -> f64 {
    let n = h.counts().len();
    for t in 0..n {
        if h.counts()[t] == 0 {
            continue;
        }
        let (lower, below) = h.sums(0..t + 1);
        let (upper, above) = h.sums(t + 1..n);
        if above > 0.0 && (lower / below + upper / above) / 2.0 <= h.measurement(t) {
            return h.measurement(t);
        }
    }
    let (sum, count) = h.sums(0..n);
    sum / count
}

/// The range of bins that leave neither class empty.
fn class_range(cumulative: &[f64], above: impl Fn(usize) -> f64) -> (usize, usize) {
    let n = cumulative.len();
    let first = cumulative
        .iter()
        .position(|p| p.abs() >= f64::EPSILON)
        .unwrap_or(0);
    let last = (first..n)
        .rev()
        .find(|&i| above(i).abs() >= f64::EPSILON)
        .unwrap_or(n - 1);
    (first, last)
}

/// The Shannon entropy of the bins of one class of total probability `weight`.
fn shannon(p: &[f64], weight: f64) -> f64 {
    let mut entropy = 0.0;
    for &v in p.iter().filter(|&&v| v > 0.0) {
        entropy -= v / weight * (v / weight).ln();
    }
    entropy
}

fn maximum_entropy(h: &Histogram) -> usize {
    let (p, cumulative) = h.probabilities();
    let n = p.len();
    // Summed from the top, so that a class of one bin has exactly its weight.
    let mut above = vec![0.0; n];
    for i in (0..n - 1).rev() {
        above[i] = above[i + 1] + p[i + 1];
    }
    let (first, last) = class_range(&cumulative, |i| above[i]);
    // ITK 5.4.8 moves the threshold only for a gain of more than 1e-5, so its
    // answer can be a bin short of the true maximum.
    let (mut best, mut threshold) = (f64::MIN_POSITIVE, 0);
    for t in first..=last {
        let entropy = shannon(&p[..=t], cumulative[t]) + shannon(&p[t + 1..], above[t]);
        if entropy > best + 1e-5 {
            (best, threshold) = (entropy, t);
        }
    }
    threshold
}

/// The bin maximising the sum of the two classes' Renyi entropies of order
/// `alpha`.
fn renyi_bin(p: &[f64], cumulative: &[f64], first: usize, last: usize, alpha: f64) -> usize {
    let (mut best, mut threshold) = (0.0, 0);
    for t in first..=last {
        let below = cumulative[t];
        let above = 1.0 - cumulative[t];
        let sum = |bins: &[f64], weight: f64, f: fn(f64) -> f64| {
            bins.iter().fold(0.0, |s, &v| s + f(v / weight))
        };
        let entropy = if alpha == 1.0 {
            shannon(&p[..=t], below) + shannon(&p[t + 1..], above)
        } else {
            let f: fn(f64) -> f64 = if alpha < 1.0 { f64::sqrt } else { |x| x * x };
            let upper = if above == 0.0 {
                0.0
            } else {
                sum(&p[t + 1..], above, f)
            };
            let product = sum(&p[..=t], below, f) * upper;
            if product > 0.0 {
                product.ln() / (1.0 - alpha)
            } else {
                0.0
            }
        };
        if entropy > best {
            (best, threshold) = (entropy, t);
        }
    }
    threshold
}

fn renyi(h: &Histogram) -> usize {
    let (p, cumulative) = h.probabilities();
    let (first, last) = class_range(&cumulative, |i| 1.0 - cumulative[i]);
    let mut t = [0.5, 1.0, 2.0].map(|alpha| renyi_bin(&p, &cumulative, first, last, alpha));
    t.sort_unstable();
    let close = |a: usize, b: usize| a.abs_diff(b) <= 5;
    let beta: [f64; 3] = match (close(t[0], t[1]), close(t[1], t[2])) {
        (true, false) => [0.0, 1.0, 3.0],
        (false, true) => [3.0, 1.0, 0.0],
        _ => [1.0, 2.0, 1.0],
    };
    let omega = cumulative[t[2]] - cumulative[t[0]];
    let [a, b, c] = t.map(|v| v as f64);
    let combined = a * (cumulative[t[0]] + 0.25 * omega * beta[0])
        + 0.25 * b * omega * beta[1]
        + c * (1.0 - cumulative[t[2]] + 0.25 * omega * beta[2]);
    // The weights add to one, so equal bins must give that bin, not one less.
    ((combined + 1e-9).floor() as usize).min(p.len() - 1)
}

fn shanbhag(h: &Histogram) -> usize {
    let (p, cumulative) = h.probabilities();
    let n = p.len();
    let (first, last) = class_range(&cumulative, |i| 1.0 - cumulative[i]);
    let (mut best, mut threshold) = (f64::MAX, 0);
    for t in first..=last {
        let term = 0.5 / cumulative[t];
        let mut lower = 0.0;
        for i in 1..=t {
            lower -= p[i] * (1.0 - term * cumulative[i - 1]).ln();
        }
        lower *= term;
        let term = 0.5 / (1.0 - cumulative[t]);
        let mut upper = 0.0;
        for i in t + 1..n {
            upper -= p[i] * (1.0 - term * (1.0 - cumulative[i])).ln();
        }
        // An empty upper class makes this NaN, which is never the smallest.
        upper *= term;
        let difference = (lower - upper).abs();
        if difference < best {
            (best, threshold) = (difference, t);
        }
    }
    threshold
}

fn moments(h: &Histogram) -> usize {
    let (p, _) = h.probabilities();
    let [m1, m2, m3] = [1, 2, 3].map(|order| {
        p.iter()
            .enumerate()
            .fold(0.0, |sum, (i, &v)| sum + (i as f64).powi(order) * v)
    });
    let determinant = m2 - m1 * m1;
    let c0 = (-m2 * m2 + m1 * m3) / determinant;
    let c1 = (-m3 + m2 * m1) / determinant;
    let discriminant = c1 * c1 - 4.0 * c0;
    // One occupied bin has no two-level equivalent.
    if !(determinant > 0.0 && discriminant >= 0.0) {
        return 0;
    }
    let z0 = 0.5 * (-c1 - discriminant.sqrt());
    let z1 = 0.5 * (-c1 + discriminant.sqrt());
    let fraction = (z1 - m1) / (z1 - z0);
    let total = h.total();
    let mut count = 0.0;
    h.counts()
        .iter()
        .position(|&c| {
            count += c as f64;
            count / total > fraction
        })
        .unwrap_or(0)
}

fn otsu_bin(h: &Histogram) -> usize {
    let n = h.counts().len();
    let total = h.total();
    let (sum, _) = h.sums(0..n);
    let (mut weight, mut partial) = (0.0, 0.0);
    let (mut best, mut threshold) = (-1.0, 0);
    for t in 0..n - 1 {
        let count = h.counts()[t] as f64;
        weight += count;
        partial += h.measurement(t) * count;
        let mut between = 0.0;
        if weight > 0.0 {
            between += partial * partial / weight;
        }
        if total - weight > 0.0 {
            between += (sum - partial) * (sum - partial) / (total - weight);
        }
        if between > best * (1.0 + 1e-12) {
            (best, threshold) = (between, t);
        }
    }
    threshold
}

fn yen(h: &Histogram) -> usize {
    let (p, cumulative) = h.probabilities();
    let n = p.len();
    let mut squares_above = vec![0.0; n];
    for i in (0..n - 1).rev() {
        squares_above[i] = squares_above[i + 1] + p[i + 1] * p[i + 1];
    }
    let log = |v: f64| if v > 0.0 { v.ln() } else { 0.0 };
    let mut squares = 0.0;
    let (mut best, mut threshold) = (f64::NEG_INFINITY, 0);
    for t in 0..n {
        squares += p[t] * p[t];
        let criterion =
            -log(squares * squares_above[t]) + 2.0 * log(cumulative[t] * (1.0 - cumulative[t]));
        if criterion > best {
            (best, threshold) = (criterion, t);
        }
    }
    threshold
}
