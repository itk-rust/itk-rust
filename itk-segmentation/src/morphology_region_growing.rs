//! Region growing from seeds: `NeighborhoodConnected`, `ConfidenceConnected`,
//! and `IsolatedConnected`. [`connected_threshold`](crate::connected_threshold)
//! is the plain form.
//!
//! All of these grow through pixels that share a face, ITK's default, return a
//! mask of 0 and 1, and refuse seeds outside the image (ITK ignores them).

use itk_core::{Error, Image, Pixel, PixelType, Result};

use crate::components::Connectivity;
use crate::morphology_grid::{
    Grid, buffer, check_ordered, highest, lowest, neighbor_steps, push, seed_offset,
};
use crate::morphology_kernel::FlatStructuringElement;

/// Marks the seeds, and everything reachable from them through pixels that
/// `accept`. The seeds are marked and grown from whether or not they pass.
fn grow(grid: &Grid, seeds: &[usize], accept: impl Fn(usize) -> bool) -> Result<Vec<u8>> {
    let steps = neighbor_steps(grid.ndim, Connectivity::Face);
    let mut out = buffer(grid.len, 0u8)?;
    let mut stack = Vec::new();
    for &seed in seeds {
        if out[seed] == 0 {
            out[seed] = 1;
            push(&mut stack, seed)?;
        }
    }
    while let Some(p) = stack.pop() {
        let index = grid.index(p);
        for step in &steps {
            if let Some(q) = grid.step(&index, step)
                && out[q] == 0
                && accept(q)
            {
                out[q] = 1;
                push(&mut stack, q)?;
            }
        }
    }
    Ok(out)
}

fn seed_offsets<T: Pixel>(image: &Image<T>, seeds: &[Vec<usize>]) -> Result<Vec<usize>> {
    seeds
        .iter()
        .map(|s| seed_offset(image.geometry(), s))
        .collect()
}

/// The pixels connected to a seed whose whole box neighbourhood, of the given
/// radius, lies in `lower..=upper` (ITK's `NeighborhoodConnectedImageFilter`,
/// whose default radius is 1 along each axis).
///
/// As in ITK, a seed is marked, and grown from, even when its own
/// neighbourhood does not pass. Past the border the edge pixel repeats.
///
/// # Errors
///
/// If a seed is outside the image, the radius has the wrong number of axes or
/// is too large, the image contains NaN, or memory runs out.
pub fn neighborhood_connected<T: Pixel>(
    image: &Image<T>,
    seeds: &[Vec<usize>],
    lower: f64,
    upper: f64,
    radius: &[usize],
) -> Result<Image<u8>> {
    check_ordered(image)?;
    let offsets = seed_offsets(image, seeds)?;
    let passes = image.map(|v| u8::from((lower..=upper).contains(&v.to_f64())));
    // A neighbourhood passes when the smallest flag in it is set.
    let whole = FlatStructuringElement::box_(radius)?.extreme(&passes, 1, |a, b| a < b)?;
    let mask = grow(&Grid::new(image.geometry()), &offsets, |p| whole[p] != 0)?;
    Image::new(image.geometry().clone(), mask)
}

/// The settings of [`confidence_connected`], with ITK's defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConfidenceConnected {
    /// The half width of the accepted range, in standard deviations.
    pub multiplier: f64,
    /// How often the statistics are taken again from the region found.
    pub number_of_iterations: usize,
    /// The radius of the box around each seed that gives the first statistics.
    pub initial_neighborhood_radius: usize,
}

impl Default for ConfidenceConnected {
    fn default() -> Self {
        Self {
            multiplier: 2.5,
            number_of_iterations: 4,
            initial_neighborhood_radius: 1,
        }
    }
}

/// The outcome of [`confidence_connected`].
#[derive(Clone, Debug)]
pub struct ConfidenceRegion {
    /// 1 in the region, 0 elsewhere.
    pub mask: Image<u8>,
    /// The mean from which the final range was computed (ITK's `GetMean`).
    pub mean: f64,
    /// The sample variance from which it was computed (ITK's `GetVariance`).
    pub variance: f64,
}

/// The mean and sample variance of some values; one value has variance 0.
fn mean_variance(values: impl Iterator<Item = f64>) -> (f64, f64) {
    let (mut n, mut sum, mut squares) = (0.0, 0.0, 0.0);
    for v in values {
        n += 1.0;
        sum += v;
        squares += v * v;
    }
    let variance = if n > 1.0 {
        f64::max((squares - sum * sum / n) / (n - 1.0), 0.0)
    } else {
        0.0
    };
    (sum / n, variance)
}

/// A threshold as ITK applies it: kept within the pixel type, and cut off
/// towards zero for integer pixels.
fn as_pixel<T: Pixel>(value: f64) -> f64 {
    let value = value.clamp(lowest::<T>().to_f64(), highest::<T>().to_f64());
    match T::TYPE {
        PixelType::F32 | PixelType::F64 => T::from_f64(value).to_f64(),
        _ => value.trunc(),
    }
}

/// Grows a region of values within `multiplier` standard deviations of the
/// mean around the seeds, then takes the statistics of the region and grows
/// again (ITK's `ConfidenceConnectedImageFilter`).
///
/// The range always includes the seeds' own values. For integer pixels its
/// ends are cut off towards zero, as in ITK.
///
/// A region of one pixel has variance 0 here. ITK divides zero by zero there,
/// gets NaN, and returns an empty mask, or for integer pixels whatever a NaN
/// threshold converts to.
///
/// # Errors
///
/// If there is no seed or one is outside the image, the multiplier is negative
/// or not finite, the radius exceeds 64, the image contains NaN or infinity,
/// or memory runs out.
pub fn confidence_connected<T: Pixel>(
    image: &Image<T>,
    seeds: &[Vec<usize>],
    settings: ConfidenceConnected,
) -> Result<ConfidenceRegion> {
    let ConfidenceConnected {
        multiplier,
        number_of_iterations,
        initial_neighborhood_radius: radius,
    } = settings;
    if !(multiplier >= 0.0 && multiplier.is_finite()) {
        return Err(Error::invalid("the multiplier must be zero or positive"));
    }
    if image.data().iter().any(|v| !v.to_f64().is_finite()) {
        return Err(Error::invalid(
            "the image contains values that are not finite",
        ));
    }
    let offsets = seed_offsets(image, seeds)?;
    if offsets.is_empty() {
        return Err(Error::invalid("at least one seed is needed"));
    }
    let grid = Grid::new(image.geometry());
    let around = FlatStructuringElement::box_(&vec![radius; grid.ndim])?.offsets();
    let data = image.data();
    let value = |p: usize| data[p].to_f64();

    // Every seed's box has as many values, so pooling them also averages the
    // boxes' means. Past the border the edge pixel repeats.
    let (mut mean, mut variance) = mean_variance(offsets.iter().flat_map(|&seed| {
        let index = grid.index(seed);
        around.iter().map(move |step| {
            let mut p = 0;
            for (a, &i) in index.iter().enumerate() {
                let j = i.saturating_add_signed(step[a]).min(grid.size[a] - 1);
                p += j * grid.strides[a];
            }
            value(p)
        })
    }));
    let low_seed = offsets
        .iter()
        .map(|&s| value(s))
        .fold(f64::INFINITY, f64::min);
    let high_seed = offsets
        .iter()
        .map(|&s| value(s))
        .fold(f64::NEG_INFINITY, f64::max);
    let range = |mean: f64, variance: f64| {
        let spread = multiplier * variance.sqrt();
        (
            as_pixel::<T>((mean - spread).min(low_seed)),
            as_pixel::<T>((mean + spread).max(high_seed)),
        )
    };
    let fill =
        |(low, high): (f64, f64)| grow(&grid, &offsets, |p| (low..=high).contains(&value(p)));

    let mut used = range(mean, variance);
    let mut mask = fill(used)?;
    for _ in 0..number_of_iterations {
        (mean, variance) = mean_variance((0..grid.len).filter(|&p| mask[p] != 0).map(value));
        let next = range(mean, variance);
        // The same range gives the same region, and so on to the end.
        if next == used {
            break;
        }
        used = next;
        mask = fill(used)?;
    }
    Ok(ConfidenceRegion {
        mask: Image::new(image.geometry().clone(), mask)?,
        mean,
        variance,
    })
}

/// The settings of [`isolated_connected`], with ITK's defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IsolatedConnected {
    /// The lowest value to consider. By default, that of the pixel type.
    pub lower: f64,
    /// The highest value to consider. By default, that of the pixel type.
    pub upper: f64,
    /// The search stops when its bounds are this close.
    pub isolated_value_tolerance: f64,
    /// Search for the upper threshold (default), or else for the lower.
    pub find_upper_threshold: bool,
}

impl Default for IsolatedConnected {
    fn default() -> Self {
        Self {
            lower: f64::NEG_INFINITY,
            upper: f64::INFINITY,
            isolated_value_tolerance: 1.0,
            find_upper_threshold: true,
        }
    }
}

/// The outcome of [`isolated_connected`].
#[derive(Clone, Debug)]
pub struct IsolatedRegion {
    /// 1 in the region grown from the first seeds, 0 elsewhere.
    pub mask: Image<u8>,
    /// The threshold found (ITK's `GetIsolatedValue`).
    pub isolated_value: f64,
    /// Whether the region misses a first seed or reaches a second one (ITK's
    /// `GetThresholdingFailed`).
    pub thresholding_failed: bool,
}

/// Searches by bisection for the widest threshold at which the region grown
/// from `seeds1` does not reach `seeds2` (ITK's
/// `IsolatedConnectedImageFilter`).
///
/// A first seed whose value is outside the range grows nothing.
///
/// # Errors
///
/// If either list of seeds is empty or holds a seed outside the image, `lower`
/// exceeds `upper`, the tolerance is not positive (or not a whole number for
/// integer pixels, where ITK may never stop), the image contains NaN, or
/// memory runs out.
pub fn isolated_connected<T: Pixel>(
    image: &Image<T>,
    seeds1: &[Vec<usize>],
    seeds2: &[Vec<usize>],
    settings: IsolatedConnected,
) -> Result<IsolatedRegion> {
    check_ordered(image)?;
    let first = seed_offsets(image, seeds1)?;
    let second = seed_offsets(image, seeds2)?;
    if first.is_empty() || second.is_empty() {
        return Err(Error::invalid("both sets of seeds need at least one seed"));
    }
    let integral = !matches!(T::TYPE, PixelType::F32 | PixelType::F64);
    let tolerance = settings.isolated_value_tolerance;
    if !(tolerance > 0.0 && tolerance.is_finite()) || (integral && tolerance.fract() != 0.0) {
        return Err(Error::invalid(format!(
            "the tolerance {tolerance} must be positive, and whole for integer pixels"
        )));
    }
    if settings.lower.is_nan() || settings.upper.is_nan() || settings.lower > settings.upper {
        return Err(Error::invalid("the lower limit exceeds the upper one"));
    }
    let grid = Grid::new(image.geometry());
    let data = image.data();
    let fill = |low: f64, high: f64| {
        let accept = |p: usize| (low..=high).contains(&data[p].to_f64());
        let seeds: Vec<usize> = first.iter().copied().filter(|&p| accept(p)).collect();
        grow(&grid, &seeds, accept)
    };
    // The arithmetic of the search happens in the pixel type.
    let round = |v: f64| as_pixel::<T>(v);
    let limits = (round(settings.lower), round(settings.upper));
    let tolerance = match T::TYPE {
        PixelType::F32 => f64::from(tolerance as f32),
        _ => tolerance,
    };
    let add = |a: f64, b: f64| match T::TYPE {
        PixelType::F32 => f64::from(a as f32 + b as f32),
        _ => a + b,
    };
    // Bisection of a range of doubles ends well within this.
    const MOST_STEPS: usize = 2200;

    let (mut low, mut high) = limits;
    let find_upper = settings.find_upper_threshold;
    let mut guess = if find_upper { high } else { low };
    for step in 0..MOST_STEPS {
        let narrow = if find_upper {
            add(low, tolerance) >= guess
        } else {
            add(guess, tolerance) >= high
        };
        if narrow {
            break;
        }
        let region = if find_upper {
            fill(limits.0, guess)?
        } else {
            fill(guess, limits.1)?
        };
        let reached = second.iter().any(|&p| region[p] != 0);
        let before = (low, high);
        // Too wide a range reaches the second seeds.
        if reached == find_upper {
            high = guess;
        } else {
            low = guess;
        }
        // Rounding can leave the bounds where they were, for ever.
        if step > 0 && before == (low, high) {
            break;
        }
        let sum = high + low;
        guess = round(if sum.is_finite() {
            sum / 2.0
        } else {
            high / 2.0 + low / 2.0
        });
    }
    let isolated_value = if find_upper { low } else { high };
    let mask = if find_upper {
        fill(limits.0, isolated_value)?
    } else {
        fill(isolated_value, limits.1)?
    };
    let thresholding_failed =
        first.iter().any(|&p| mask[p] == 0) || second.iter().any(|&p| mask[p] != 0);
    Ok(IsolatedRegion {
        mask: Image::new(image.geometry().clone(), mask)?,
        isolated_value,
        thresholding_failed,
    })
}
