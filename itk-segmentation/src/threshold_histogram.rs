//! Histograms and the automatic threshold methods that read them, after ITK's
//! `HistogramThresholdCalculator` classes.
//!
//! The methods were written from their published descriptions and checked
//! against ITK 5.4.8 by comparing results; no ITK source was used.

use itk_core::{Error, Image, Pixel, PixelType, Result};

/// The most bins a [`Histogram`] holds. Several methods take time that grows
/// with the square of the number of bins.
const MAX_BINS: usize = 1 << 16;

/// Equal-width bins over a range of values, with the edges ITK's histogram has.
///
/// As in ITK, the bin width is computed in single precision. Each bin includes
/// its lower edge, and the last one its upper edge too.
#[derive(Clone, Debug, PartialEq)]
pub struct Histogram {
    lower: f64,
    upper: f64,
    width: f32,
    counts: Vec<u64>,
}

impl Histogram {
    /// A histogram with these counts over `lower..=upper`.
    ///
    /// # Errors
    ///
    /// If there are no bins or more than 65536, nothing is counted or the total
    /// exceeds 2^53, or the range is reversed or too wide.
    pub fn new(counts: Vec<u64>, lower: f64, upper: f64) -> Result<Self> {
        if counts.is_empty() || counts.len() > MAX_BINS {
            return Err(Error::invalid("a histogram has between 1 and 65536 bins"));
        }
        let total = counts.iter().try_fold(0u64, |t, &c| t.checked_add(c));
        if !total.is_some_and(|t| t > 0 && t <= 1 << 53) {
            return Err(Error::invalid(
                "a histogram counts between 1 and 2^53 values",
            ));
        }
        let width = (upper as f32 - lower as f32) / counts.len() as f32;
        if !(lower <= upper && lower.is_finite() && upper.is_finite() && width.is_finite()) {
            return Err(Error::invalid("histogram range"));
        }
        Ok(Self {
            lower,
            upper,
            width,
            counts,
        })
    }

    /// The histogram of an image, as ITK's threshold filters build it.
    ///
    /// With `auto_minimum_maximum`, the range runs from the smallest pixel to a
    /// little past the largest: by one hundredth of a bin. Without it, the range
    /// is that of the integer pixel type, widened by a half at each end.
    ///
    /// # Errors
    ///
    /// As [`Histogram::new`]; also if a pixel is not finite, or the range of a
    /// floating-point type is asked for.
    pub fn from_image<T: Pixel>(
        image: &Image<T>,
        bins: usize,
        auto_minimum_maximum: bool,
    ) -> Result<Self> {
        if bins == 0 || bins > MAX_BINS {
            return Err(Error::invalid("a histogram has between 1 and 65536 bins"));
        }
        let (lower, upper) = if auto_minimum_maximum {
            let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
            for v in image.data().iter().map(|v| v.to_f64()) {
                if !v.is_finite() {
                    return Err(Error::invalid(
                        "the image holds values that are not finite, so it has no histogram",
                    ));
                }
                (min, max) = (min.min(v), max.max(v));
            }
            (min, max + (max - min) / bins as f64 / 100.0)
        } else {
            let (min, max) = type_range(T::TYPE)?;
            (min - 0.5, max + 0.5)
        };
        let width = (upper as f32 - lower as f32) / bins as f32;
        if !width.is_finite() {
            return Err(Error::invalid("histogram range"));
        }
        let mut histogram = Self {
            lower,
            upper,
            width,
            counts: vec![0; bins],
        };
        for v in image.data() {
            let bin = histogram.index_of(v.to_f64());
            histogram.counts[bin] += 1;
        }
        Ok(histogram)
    }

    /// The number of values counted in each bin.
    #[must_use]
    pub fn counts(&self) -> &[u64] {
        &self.counts
    }

    /// The middle of bin `bin`, which ITK calls its measurement. A bin past the
    /// end gives the last one.
    #[must_use]
    pub fn measurement(&self, bin: usize) -> f64 {
        let bin = bin.min(self.counts.len() - 1);
        f64::midpoint(self.bin_min(bin), self.bin_max(bin))
    }

    /// The lower edge of a bin.
    #[must_use]
    pub fn bin_min(&self, bin: usize) -> f64 {
        let bin = bin.min(self.counts.len() - 1);
        self.lower + f64::from(bin as f32 * self.width)
    }

    /// The upper edge of a bin.
    #[must_use]
    pub fn bin_max(&self, bin: usize) -> f64 {
        if bin + 1 >= self.counts.len() {
            self.upper
        } else {
            self.lower + f64::from((bin + 1) as f32 * self.width)
        }
    }

    /// The bin holding a value inside the range; the nearest end otherwise.
    fn index_of(&self, value: f64) -> usize {
        let (mut first, mut last) = (0, self.counts.len() - 1);
        while first < last {
            let middle = usize::midpoint(first, last);
            if value < self.bin_max(middle) {
                last = middle;
            } else {
                first = middle + 1;
            }
        }
        first
    }

    pub(crate) fn total(&self) -> f64 {
        self.counts.iter().sum::<u64>() as f64
    }

    /// Relative frequencies and their running sum.
    pub(crate) fn probabilities(&self) -> (Vec<f64>, Vec<f64>) {
        let total = self.total();
        let p: Vec<f64> = self.counts.iter().map(|&c| c as f64 / total).collect();
        let cumulative = p
            .iter()
            .scan(0.0, |sum, &v| {
                *sum += v;
                Some(*sum)
            })
            .collect();
        (p, cumulative)
    }

    /// The sum of `measurement * count`, and of `count`, over some bins.
    pub(crate) fn sums(&self, bins: std::ops::Range<usize>) -> (f64, f64) {
        bins.fold((0.0, 0.0), |(sum, count), i| {
            let c = self.counts[i] as f64;
            (sum + self.measurement(i) * c, count + c)
        })
    }
}

/// The smallest and largest value of an integer pixel type.
fn type_range(t: PixelType) -> Result<(f64, f64)> {
    Ok(match t {
        PixelType::U8 => (0.0, f64::from(u8::MAX)),
        PixelType::I8 => (f64::from(i8::MIN), f64::from(i8::MAX)),
        PixelType::U16 => (0.0, f64::from(u16::MAX)),
        PixelType::I16 => (f64::from(i16::MIN), f64::from(i16::MAX)),
        PixelType::U32 => (0.0, f64::from(u32::MAX)),
        PixelType::I32 => (f64::from(i32::MIN), f64::from(i32::MAX)),
        PixelType::F32 | PixelType::F64 => {
            return Err(Error::unsupported(
                "a histogram of a floating-point image needs its minimum and maximum",
            ));
        }
    })
}
