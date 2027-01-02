//! Intensity mapping, normalisation, and masking, after ITK's
//! `ITKImageIntensity` module.

use itk_core::{Error, Image, Pixel, Result};

use crate::math::{RealPixel, map_at, nearly_zero, zip};

/// An S shaped map of intensities (`SigmoidImageFilter`):
/// `(maximum - minimum) / (1 + exp(-(value - beta) / alpha)) + minimum`.
/// ITK's defaults are `alpha` 1, `beta` 0, and the output type's whole range.
/// A negative `alpha` reverses the map.
#[must_use]
pub fn sigmoid<T: Pixel, U: Pixel>(
    image: &Image<T>,
    alpha: f64,
    beta: f64,
    minimum: U,
    maximum: U,
) -> Image<U> {
    let (low, high) = (minimum.to_f64(), maximum.to_f64());
    map_at(image, move |_, v| {
        let s = 1.0 / (1.0 + (-(v.to_f64() - beta) / alpha).exp());
        U::from_f64((high - low) * s + low)
    })
}

/// A sum that keeps the low order bits a plain one loses (Neumaier).
fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let (mut sum, mut lost) = (0.0f64, 0.0f64);
    for v in values {
        let next = sum + v;
        lost += if sum.abs() >= v.abs() {
            (sum - next) + v
        } else {
            (v - next) + sum
        };
        sum = next;
    }
    sum + lost
}

/// Divides every pixel by `sum / constant`, so that the image sums to
/// `constant` (`NormalizeToConstantImageFilter`; its default constant is 1).
///
/// The output is floating point. For an integer image ITK first truncates the
/// divisor to the integer pixel type; this does not.
///
/// # Errors
///
/// If the sum of the pixels is not finite, `sum / constant` is too large for the
/// output type, or it is zero to within a tenth of the output type's machine
/// epsilon, which ITK also refuses.
pub fn normalize_to_constant<T: Pixel, U: RealPixel>(
    image: &Image<T>,
    constant: f64,
) -> Result<Image<U>> {
    let sum = compensated_sum(image.data().iter().map(|v| v.to_f64()));
    let divisor = U::from_f64(sum / constant).to_f64();
    // Only a constant of zero may divide everything down to zero.
    let overflowed = divisor.is_infinite() && constant != 0.0;
    if !sum.is_finite() || divisor.is_nan() || overflowed || nearly_zero::<U>(divisor) {
        return Err(Error::invalid(format!(
            "cannot normalize: the sum {sum} over the constant {constant} is not a usable divisor"
        )));
    }
    Ok(map_at(image, move |_, v| U::from_f64(v.to_f64() / divisor)))
}

/// Keeps pixels where the mask equals `masking_value` and writes `outside`
/// elsewhere (`MaskNegatedImageFilter`; ITK's defaults for both are 0). The
/// opposite of [`crate::mask`].
///
/// # Errors
///
/// If the image and mask do not occupy the same grid.
pub fn mask_negated<T: Pixel, M: Pixel>(
    image: &Image<T>,
    mask: &Image<M>,
    masking_value: M,
    outside: T,
) -> Result<Image<T>> {
    zip(
        image,
        mask,
        move |v, m| {
            if m == masking_value { v } else { outside }
        },
    )
}

/// [`crate::mask`] with a chosen value for what the mask leaves out: keeps pixels
/// where the mask differs from `masking_value` (`MaskImageFilter` with
/// `SetMaskingValue`).
///
/// # Errors
///
/// If the image and mask do not occupy the same grid.
pub fn mask_with_value<T: Pixel, M: Pixel>(
    image: &Image<T>,
    mask: &Image<M>,
    masking_value: M,
    outside: T,
) -> Result<Image<T>> {
    zip(
        image,
        mask,
        move |v, m| {
            if m == masking_value { outside } else { v }
        },
    )
}

/// The most histogram levels and match points accepted.
const MAXIMUM_LEVELS: usize = 1 << 20;
const MAXIMUM_POINTS: usize = 1 << 12;

/// What histogram matching takes from one image.
struct Landmarks {
    minimum: f64,
    maximum: f64,
    /// The lower end of the histogram, the quantiles, and the maximum.
    table: Vec<f64>,
}

/// A histogram of equal bins, with the bin edges ITK computes: the width in
/// single precision, and the edges in the pixel type.
struct Bins {
    low: Vec<f64>,
    high: Vec<f64>,
    count: Vec<u64>,
    total: u64,
}

impl Bins {
    fn new<T: RealPixel>(levels: usize, low: f64, high: f64, values: &[T]) -> Self {
        let width = (high as f32 - low as f32) / levels as f32;
        let edge = |k: f32| -> f64 {
            if T::TYPE == itk_core::PixelType::F32 {
                // The product and sum are rounded once.
                f64::from((low + f64::from(k) * f64::from(width)) as f32)
            } else {
                low + f64::from(k * width)
            }
        };
        let lows: Vec<f64> = (0..levels).map(|j| edge(j as f32)).collect();
        let mut highs: Vec<f64> = (0..levels).map(|j| edge(j as f32 + 1.0)).collect();
        if let Some(last) = highs.last_mut() {
            *last = high;
        }
        let mut count = vec![0u64; levels];
        let mut total = 0;
        for v in values.iter().map(|v| v.to_f64()) {
            if v >= low && v <= high {
                let bin = lows.partition_point(|&edge| edge <= v).saturating_sub(1);
                count[bin] += 1;
                total += 1;
            }
        }
        Self {
            low: lows,
            high: highs,
            count,
            total,
        }
    }

    /// The value below which a fraction `p` of the counts lie, interpolated
    /// within its bin, counting from the nearer end.
    fn quantile(&self, p: f64) -> f64 {
        let levels = self.count.len();
        let total = self.total as f64;
        let mut cumulated = 0.0;
        if p < 0.5 {
            let (mut k, mut below) = (0, 0.0);
            loop {
                let frequency = self.count[k] as f64;
                cumulated += frequency;
                let reached = cumulated / total;
                if reached >= p || k + 1 == levels {
                    let share = frequency / total;
                    return self.low[k] + (p - below) / share * (self.high[k] - self.low[k]);
                }
                below = reached;
                k += 1;
            }
        } else {
            let (mut k, mut above) = (levels - 1, 1.0);
            loop {
                let frequency = self.count[k] as f64;
                cumulated += frequency;
                let reached = 1.0 - cumulated / total;
                if reached <= p || k == 0 {
                    let share = frequency / total;
                    return self.high[k] - (above - p) / share * (self.high[k] - self.low[k]);
                }
                above = reached;
                k -= 1;
            }
        }
    }
}

fn landmarks<T: RealPixel>(
    image: &Image<T>,
    levels: usize,
    points: usize,
    threshold_at_mean: bool,
) -> Result<Landmarks> {
    let (mut minimum, mut maximum, mut sum) = (f64::INFINITY, f64::NEG_INFINITY, 0.0);
    for v in image.data().iter().map(|v| v.to_f64()) {
        if !v.is_finite() {
            return Err(Error::invalid(
                "histogram matching needs finite pixel values",
            ));
        }
        minimum = minimum.min(v);
        maximum = maximum.max(v);
        sum += v;
    }
    let threshold = if threshold_at_mean {
        // Rounding can carry the mean of a constant image past its maximum.
        T::from_f64(sum / image.data().len() as f64)
            .to_f64()
            .min(maximum)
    } else {
        minimum
    };
    // The bin width is computed in single precision, as in ITK.
    if !(maximum as f32 - threshold as f32).is_finite() {
        return Err(Error::invalid(
            "histogram matching needs an intensity range that single precision can hold",
        ));
    }
    let mut bins = Bins::new(levels, threshold, maximum, image.data());
    // ITK widens the first bin down to the image minimum after counting.
    bins.low[0] = minimum;
    let step = 1.0 / (points as f64 + 1.0);
    let mut table = Vec::with_capacity(points + 2);
    table.push(threshold);
    table.extend((1..=points).map(|j| bins.quantile(j as f64 * step)));
    table.push(maximum);
    Ok(Landmarks {
        minimum,
        maximum,
        table,
    })
}

/// The slope between two spans, or zero where the source span is empty.
fn slope(source: f64, reference: f64) -> f64 {
    if source == 0.0 {
        0.0
    } else {
        reference / source
    }
}

/// Maps the intensities of `source` so that its histogram resembles that of
/// `reference` (`HistogramMatchingImageFilter`), after Nyul, Udupa, and Zhang.
///
/// Quantiles at `match_points` equally spaced fractions are taken from a
/// histogram of `levels` bins of each image, and the map is linear between
/// them. With `threshold_at_mean` the histograms leave out pixels below each
/// image's mean, which keeps a dark background from dominating. ITK's defaults
/// are 256 levels, 1 match point, and thresholding.
///
/// The images need not share a grid. ITK also accepts integer images; cast
/// them to `f32` first. Where the mean of an `f64` image rounds to above its
/// maximum, as it can for a constant image, the maximum is the threshold; ITK
/// then gives the reference minimum instead of the maximum.
///
/// # Errors
///
/// If there are no levels or more than 2^20, more than 4096 match points, a
/// pixel that is not finite, or a range of intensities wider than `f32` holds.
pub fn histogram_matching<T: RealPixel>(
    source: &Image<T>,
    reference: &Image<T>,
    levels: usize,
    match_points: usize,
    threshold_at_mean: bool,
) -> Result<Image<T>> {
    if levels == 0 || levels > MAXIMUM_LEVELS || match_points > MAXIMUM_POINTS {
        return Err(Error::invalid(format!(
            "histogram matching needs 1 to {MAXIMUM_LEVELS} levels and at most {MAXIMUM_POINTS} match points"
        )));
    }
    let from = landmarks(source, levels, match_points, threshold_at_mean)?;
    let to = landmarks(reference, levels, match_points, threshold_at_mean)?;
    let (s, r) = (&from.table, &to.table);
    let gradients: Vec<f64> = (0..=match_points)
        .map(|j| slope(s[j + 1] - s[j], r[j + 1] - r[j]))
        .collect();
    let last = match_points + 1;
    let below = slope(s[0] - from.minimum, r[0] - to.minimum);
    let above = slope(s[last] - from.maximum, r[last] - to.maximum);
    Ok(map_at(source, |_, v| {
        let v = v.to_f64();
        T::from_f64(match s.iter().position(|&edge| v < edge) {
            Some(0) => to.minimum + (v - from.minimum) * below,
            Some(j) => r[j - 1] + (v - s[j - 1]) * gradients[j - 1],
            None => to.maximum + (v - from.maximum) * above,
        })
    }))
}
