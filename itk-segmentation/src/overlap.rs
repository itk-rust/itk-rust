use std::collections::BTreeMap;

use itk_core::{Error, Image, Pixel, Result};

/// How well two segmentations of one label agree.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Overlap {
    /// Pixels with the label in the first image.
    pub first: u64,
    /// Pixels with the label in the second image.
    pub second: u64,
    /// Pixels with the label in both.
    pub both: u64,
}

impl Overlap {
    /// `2|A∩B| / (|A| + |B|)`, the Dice coefficient.
    #[must_use]
    pub fn dice(&self) -> f64 {
        2.0 * self.both as f64 / (self.first + self.second) as f64
    }

    /// `|A∩B| / |A∪B|`, the Jaccard index.
    #[must_use]
    pub fn jaccard(&self) -> f64 {
        self.both as f64 / (self.first + self.second - self.both) as f64
    }
}

/// Overlap for every non-zero label present in either image.
///
/// # Errors
///
/// If the images do not occupy the same grid.
pub fn label_overlap<T: Pixel, U: Pixel>(
    a: &Image<T>,
    b: &Image<U>,
) -> Result<BTreeMap<i64, Overlap>> {
    if !a.geometry().same_grid(b.geometry()) {
        return Err(Error::invalid("the two images do not occupy the same grid"));
    }
    let mut out: BTreeMap<i64, Overlap> = BTreeMap::new();
    for (x, y) in a.data().iter().zip(b.data()) {
        let (x, y) = (x.to_f64().round() as i64, y.to_f64().round() as i64);
        if x != 0 {
            out.entry(x).or_default().first += 1;
        }
        if y != 0 {
            out.entry(y).or_default().second += 1;
        }
        if x != 0 && x == y {
            out.entry(x).or_default().both += 1;
        }
    }
    Ok(out)
}
