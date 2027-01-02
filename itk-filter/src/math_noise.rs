//! Simulated noise, after ITK's `ITKImageNoise` module.
//!
//! Each filter takes a seed and gives the same image for the same input and
//! seed, however many processors run it. The random numbers are not ITK's, so
//! the results match ITK's statistically, not pixel by pixel; nor does a seed
//! of zero or any other value mean what it does there. Results are limited to
//! the finite range of the pixel type, as in ITK; integer types round to
//! nearest. NaN pixels stay NaN except under salt and pepper.

use itk_core::{Error, Image, Pixel, Result};

use crate::math::{highest, lowest, map_at};

/// SplitMix64 (Steele, Lea, and Flood), one stream for each pixel.
struct Random(u64);

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl Random {
    fn new(seed: u64, pixel: usize) -> Self {
        Self(mix(
            mix(seed.wrapping_add(0x9e37_79b9_7f4a_7c15)) ^ pixel as u64
        ))
    }

    /// Uniform in `0..1`.
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (mix(self.0) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Normal with mean 0 and variance 1 (Box and Muller).
    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }

    /// Poisson with a small mean (Knuth).
    fn poisson(&mut self, mean: f64) -> f64 {
        let floor = (-mean).exp();
        let mut product = self.uniform();
        let mut count = 0.0;
        while product > floor {
            product *= self.uniform();
            count += 1.0;
        }
        count
    }

    /// Gamma with the given shape and unit scale (Marsaglia and Tsang).
    fn gamma(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            let boost = (1.0 - self.uniform()).powf(1.0 / shape);
            return boost * self.gamma(shape + 1.0);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = (1.0 + c * x).powi(3);
            if v > 0.0 && (1.0 - self.uniform()).ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                return d * v;
            }
        }
    }
}

/// Applies `f` to each pixel with its own random stream, and limits the result
/// to the pixel type's finite range.
fn noisy<T: Pixel>(
    image: &Image<T>,
    seed: u64,
    f: impl Fn(f64, &mut Random) -> f64 + Sync,
) -> Image<T> {
    map_at(image, |offset, v| {
        let value = f(v.to_f64(), &mut Random::new(seed, offset));
        // `clamp` leaves NaN as it is.
        T::from_f64(value.clamp(lowest::<T>(), highest::<T>()))
    })
}

fn check_deviation(value: f64) -> Result<()> {
    if value >= 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(Error::invalid(
            "a standard deviation must be zero or positive",
        ))
    }
}

/// Adds normally distributed noise (`AdditiveGaussianNoiseImageFilter`; ITK's
/// defaults are mean 0 and standard deviation 1).
///
/// # Errors
///
/// If the mean is not finite, or the standard deviation is negative or not
/// finite.
pub fn additive_gaussian_noise<T: Pixel>(
    image: &Image<T>,
    mean: f64,
    standard_deviation: f64,
    seed: u64,
) -> Result<Image<T>> {
    if !mean.is_finite() {
        return Err(Error::invalid("the noise mean must be finite"));
    }
    check_deviation(standard_deviation)?;
    Ok(noisy(image, seed, |v, random| {
        v + mean + standard_deviation * random.normal()
    }))
}

/// Replaces each pixel, with the given probability, by `salt` or `pepper` with
/// equal chance (`SaltAndPepperNoiseImageFilter`; ITK's defaults are
/// probability 0.01 and the pixel type's largest and most negative values).
///
/// # Errors
///
/// If the probability is not in `0..=1`.
pub fn salt_and_pepper_noise<T: Pixel>(
    image: &Image<T>,
    probability: f64,
    salt: T,
    pepper: T,
    seed: u64,
) -> Result<Image<T>> {
    if !(0.0..=1.0).contains(&probability) {
        return Err(Error::invalid("a probability must be from 0 to 1"));
    }
    Ok(map_at(image, |offset, v| {
        let mut random = Random::new(seed, offset);
        if random.uniform() >= probability {
            v
        } else if random.uniform() < 0.5 {
            salt
        } else {
            pepper
        }
    }))
}

/// Photon counting noise (`ShotNoiseImageFilter`): the pixel times `scale` is
/// the mean count, and the count drawn is divided by `scale`. ITK's default
/// scale is 1; a smaller one is noisier. Counts are Poisson below a mean of 50
/// and from the normal approximation above it, as in ITK. A mean of zero or
/// less gives 0.
///
/// # Errors
///
/// If `scale` is not positive and finite.
pub fn shot_noise<T: Pixel>(image: &Image<T>, scale: f64, seed: u64) -> Result<Image<T>> {
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(Error::invalid("the shot noise scale must be positive"));
    }
    Ok(noisy(image, seed, |v, random| {
        let mean = v * scale;
        let count = if mean.is_nan() || mean == f64::INFINITY {
            mean
        } else if mean <= 0.0 {
            0.0
        } else if mean < 50.0 {
            random.poisson(mean)
        } else {
            mean + mean.sqrt() * random.normal()
        };
        count / scale
    }))
}

/// Multiplicative noise (`SpeckleNoiseImageFilter`): each pixel is multiplied
/// by a gamma distributed factor with mean 1 and the given standard deviation
/// (ITK's default is 1).
///
/// # Errors
///
/// If the standard deviation is negative or not finite, or above 1e6.
pub fn speckle_noise<T: Pixel>(
    image: &Image<T>,
    standard_deviation: f64,
    seed: u64,
) -> Result<Image<T>> {
    check_deviation(standard_deviation)?;
    if standard_deviation > 1e6 {
        return Err(Error::invalid("the speckle standard deviation exceeds 1e6"));
    }
    let variance = standard_deviation * standard_deviation;
    Ok(noisy(image, seed, |v, random| {
        if standard_deviation == 0.0 {
            v
        } else if variance < 1e-10 {
            // A gamma this narrow is normal, and rounding would spoil the
            // rejection test of the general method.
            v * (1.0 + standard_deviation * random.normal())
        } else {
            v * random.gamma(1.0 / variance) * variance
        }
    }))
}
