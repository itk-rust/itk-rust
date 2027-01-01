use std::collections::BTreeMap;

use itk_core::{Error, Image, Pixel, Result};

/// Summary statistics of pixel values. NaN pixels are not counted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Statistics {
    /// The number of pixels counted.
    pub count: usize,
    /// The smallest value.
    pub min: f64,
    /// The largest value.
    pub max: f64,
    /// The arithmetic mean.
    pub mean: f64,
    /// The sample variance (divided by `count - 1`), as ITK reports it.
    pub variance: f64,
    /// The sum.
    pub sum: f64,
}

/// Welford's running statistics.
#[derive(Clone, Copy)]
struct Accumulator {
    stats: Statistics,
    m2: f64,
}

impl Accumulator {
    fn new() -> Self {
        Self {
            stats: Statistics {
                count: 0,
                min: f64::INFINITY,
                max: f64::NEG_INFINITY,
                mean: 0.0,
                variance: 0.0,
                sum: 0.0,
            },
            m2: 0.0,
        }
    }

    fn push(&mut self, v: f64) {
        if v.is_nan() {
            return;
        }
        let s = &mut self.stats;
        s.count += 1;
        s.min = s.min.min(v);
        s.max = s.max.max(v);
        s.sum += v;
        let delta = v - s.mean;
        s.mean += delta / s.count as f64;
        self.m2 += delta * (v - s.mean);
    }

    fn finish(mut self) -> Statistics {
        if self.stats.count == 0 {
            (self.stats.min, self.stats.max) = (0.0, 0.0);
        } else if self.stats.count > 1 {
            self.stats.variance = self.m2 / (self.stats.count - 1) as f64;
        }
        self.stats
    }
}

/// Statistics over the whole image.
#[must_use]
pub fn statistics<T: Pixel>(image: &Image<T>) -> Statistics {
    let mut a = Accumulator::new();
    for v in image.data() {
        a.push(v.to_f64());
    }
    a.finish()
}

/// Statistics for each label value of a label map, including zero.
///
/// # Errors
///
/// If the two images do not occupy the same grid.
pub fn label_statistics<T: Pixel, L: Pixel>(
    image: &Image<T>,
    labels: &Image<L>,
) -> Result<BTreeMap<i64, Statistics>> {
    if !image.geometry().same_grid(labels.geometry()) {
        return Err(Error::invalid(
            "image and labels do not occupy the same grid",
        ));
    }
    let mut map: BTreeMap<i64, Accumulator> = BTreeMap::new();
    for (v, l) in image.data().iter().zip(labels.data()) {
        map.entry(l.to_f64().round() as i64)
            .or_insert_with(Accumulator::new)
            .push(v.to_f64());
    }
    Ok(map.into_iter().map(|(k, a)| (k, a.finish())).collect())
}

/// Counts in `bins` equal intervals over `minimum..=maximum`. Values outside
/// are ignored.
///
/// # Errors
///
/// If there are no bins, too many bins, or the range is empty or not finite.
pub fn histogram<T: Pixel>(
    image: &Image<T>,
    bins: usize,
    minimum: f64,
    maximum: f64,
) -> Result<Vec<u64>> {
    let width = maximum - minimum;
    if bins == 0 || bins > 1 << 24 || !(width > 0.0 && width.is_finite()) {
        return Err(Error::invalid("histogram bins or range"));
    }
    let mut counts = vec![0u64; bins];
    for v in image.data() {
        let v = v.to_f64();
        if (minimum..=maximum).contains(&v) {
            let bin = ((v - minimum) / width * bins as f64) as usize;
            counts[bin.min(bins - 1)] += 1;
        }
    }
    Ok(counts)
}
