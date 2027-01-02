use itk_core::{Error, Image, Pixel, Result};

use crate::statistics;

/// Maps the image's minimum and maximum linearly onto `minimum` and `maximum`.
/// A constant image maps to `minimum`.
///
/// The range is that of the finite values, so that one infinite pixel does not
/// flatten the rest: infinities go to the ends of the output range, and NaN
/// stays NaN, or 0 in an integer type. ITK's filter includes infinities in the
/// range. Integer results are rounded to nearest; ITK truncates them.
#[must_use]
pub fn rescale_intensity<T: Pixel, U: Pixel>(image: &Image<T>, minimum: U, maximum: U) -> Image<U> {
    let (low, high) = image
        .data()
        .iter()
        .map(|v| v.to_f64())
        .filter(|v| v.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), v| {
            (low.min(v), high.max(v))
        });
    window(image, low, high, minimum.to_f64(), maximum.to_f64())
}

fn window<T: Pixel, U: Pixel>(
    image: &Image<T>,
    low: f64,
    high: f64,
    out_low: f64,
    out_high: f64,
) -> Image<U> {
    let width = high - low;
    image.map(|v| {
        let v = v.to_f64();
        let t = if width > 0.0 {
            ((v - low) / width).clamp(0.0, 1.0)
        } else if v.is_nan() {
            v
        } else if v > high {
            1.0
        } else {
            0.0
        };
        U::from_f64(out_low + t * (out_high - out_low))
    })
}

/// The radiology window: values within `center ± width/2` map linearly onto the
/// output range, and values outside it saturate. Integer results are rounded to
/// nearest; ITK's `IntensityWindowingImageFilter` truncates them.
///
/// # Errors
///
/// If `width` is not positive or `center` is not finite.
pub fn intensity_window<T: Pixel, U: Pixel>(
    image: &Image<T>,
    center: f64,
    width: f64,
    minimum: U,
    maximum: U,
) -> Result<Image<U>> {
    if !(width > 0.0 && width.is_finite() && center.is_finite()) {
        return Err(Error::invalid("window width must be positive"));
    }
    Ok(window(
        image,
        center - width / 2.0,
        center + width / 2.0,
        minimum.to_f64(),
        maximum.to_f64(),
    ))
}

/// `(value + shift) * scale`, saturating at the pixel type's limits.
#[must_use]
pub fn shift_scale<T: Pixel>(image: &Image<T>, shift: f64, scale: f64) -> Image<T> {
    image.map(|v| T::from_f64((v.to_f64() + shift) * scale))
}

/// Limits values to `lower..=upper`.
#[must_use]
pub fn clamp<T: Pixel>(image: &Image<T>, lower: T, upper: T) -> Image<T> {
    image.map(|v| {
        if v < lower {
            lower
        } else if v > upper {
            upper
        } else {
            v
        }
    })
}

/// `maximum - value`.
#[must_use]
pub fn invert<T: Pixel>(image: &Image<T>, maximum: T) -> Image<T> {
    image.map(|v| T::from_f64(maximum.to_f64() - v.to_f64()))
}

/// Shifts and scales to zero mean and unit variance. A constant image maps to zero.
#[must_use]
pub fn normalize<T: Pixel>(image: &Image<T>) -> Image<f32> {
    let stats = statistics(image);
    let sigma = stats.variance.sqrt();
    image.map(|v| {
        if sigma > 0.0 {
            ((v.to_f64() - stats.mean) / sigma) as f32
        } else {
            0.0
        }
    })
}

/// 1 where `lower <= value <= upper`, otherwise 0.
///
/// # Errors
///
/// If `lower` exceeds `upper`, or either is NaN.
pub fn binary_threshold<T: Pixel>(image: &Image<T>, lower: f64, upper: f64) -> Result<Image<u8>> {
    if !matches!(
        lower.partial_cmp(&upper),
        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
    ) {
        return Err(Error::invalid(format!(
            "threshold range {lower}..{upper} is empty"
        )));
    }
    Ok(image.map(|v| u8::from((lower..=upper).contains(&v.to_f64()))))
}

macro_rules! binary {
    ($(#[$doc:meta])* $name:ident, $op:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// If the images do not occupy the same grid.
        pub fn $name<T: Pixel>(a: &Image<T>, b: &Image<T>) -> Result<Image<T>> {
            let op: fn(f64, f64) -> f64 = $op;
            a.zip_map(b, |x, y| T::from_f64(op(x.to_f64(), y.to_f64())))
        }
    };
}

binary!(
    /// Pixelwise sum, saturating.
    add,
    |a, b| a + b
);
binary!(
    /// Pixelwise difference, saturating.
    subtract,
    |a, b| a - b
);
binary!(
    /// Pixelwise product, saturating.
    multiply,
    |a, b| a * b
);
binary!(
    /// Pixelwise absolute difference.
    absolute_difference,
    |a, b| (a - b).abs()
);

/// Keeps pixels where the mask is non-zero and writes `outside` elsewhere.
///
/// # Errors
///
/// If the image and mask do not occupy the same grid.
pub fn mask<T: Pixel, M: Pixel>(image: &Image<T>, mask: &Image<M>, outside: T) -> Result<Image<T>> {
    image.zip_map(mask, |v, m| if m.to_f64() == 0.0 { outside } else { v })
}
