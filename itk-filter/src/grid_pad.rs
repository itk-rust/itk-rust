//! ITK's padding filters beyond [`pad`](crate::pad), which is its
//! `ConstantPadImageFilter`.

use itk_core::{Error, Image, MAX_DIM, Pixel, Result};

use crate::grid_common::{check_len, check_output, generate, geometry, position};

/// Pads each axis, asking `source` for the input index, and a number of decay
/// steps, that give the pixel at a position relative to the input's start.
fn pad_from<T: Pixel>(
    image: &Image<T>,
    lower: &[usize],
    upper: &[usize],
    source: impl Fn(isize, usize) -> (usize, usize) + Sync,
    finish: impl Fn(T, usize) -> T + Sync,
) -> Result<Image<T>> {
    let g = image.geometry();
    let ndim = g.ndim();
    check_len("lower", ndim, lower.len())?;
    check_len("upper", ndim, upper.len())?;
    let size = (0..ndim)
        .map(|a| g.size()[a].checked_add(lower[a])?.checked_add(upper[a]))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| Error::invalid("padded size is too large"))?;
    check_output(&size)?;
    let mut corner = [0.0; MAX_DIM];
    for a in 0..ndim {
        corner[a] = -(lower[a] as f64);
    }
    let origin = g.index_to_point(&corner);
    let out = geometry(&size, g.spacing(), &origin[..ndim], &g.direction())?;
    let strides = g.strides();
    generate(out, |i| {
        let mut from = [0usize; MAX_DIM];
        let mut steps = 0;
        for a in 0..ndim {
            // Sizes are limited above, so both fit in isize.
            let relative = i[a] as isize - lower[a] as isize;
            let (index, more) = source(relative, g.size()[a]);
            from[a] = index;
            steps += more;
        }
        finish(image.data()[position(&from, &strides)], steps)
    })
}

/// Pads by reflecting the image at its borders, the edge pixel included, as
/// ITK's `MirrorPadImageFilter` does: `c b a | a b c | c b a`. Original pixels
/// keep their positions.
///
/// `decay_base` fades the padding; 1 leaves it as it is. A padded pixel is
/// multiplied by `decay_base` to the power of a step count summed over the axes.
/// Along an axis, the count goes up by one for each pixel away from the image
/// through the odd-numbered reflections and stands still through the
/// even-numbered ones, as in ITK. Integer results are rounded to nearest, where
/// ITK truncates them.
///
/// # Errors
///
/// If the counts differ from the dimension, `decay_base` is negative or not
/// finite, or the result would have more than 2^31 pixels.
pub fn mirror_pad<T: Pixel>(
    image: &Image<T>,
    lower: &[usize],
    upper: &[usize],
    decay_base: f64,
) -> Result<Image<T>> {
    if !(decay_base >= 0.0 && decay_base.is_finite()) {
        return Err(Error::invalid("the decay base must be zero or positive"));
    }
    pad_from(
        image,
        lower,
        upper,
        |relative, n| {
            let length = n as isize;
            let phase = relative.rem_euclid(2 * length);
            let index = if phase < length {
                phase
            } else {
                2 * length - 1 - phase
            } as usize;
            let outside = if relative < 0 {
                relative.unsigned_abs()
            } else {
                (relative as usize + 1).saturating_sub(n)
            };
            let steps = outside.checked_sub(1).map_or(0, |past| {
                let (block, rest) = (past / n, past % n);
                if block % 2 == 0 {
                    block / 2 * n + rest + 1
                } else {
                    block.div_ceil(2) * n
                }
            });
            (index, steps)
        },
        |value, steps| {
            if steps == 0 || decay_base == 1.0 {
                value
            } else {
                T::from_f64(value.to_f64() * decay_base.powf(steps as f64))
            }
        },
    )
}

/// Pads by repeating the image periodically, as ITK's `WrapPadImageFilter`
/// does. Original pixels keep their positions.
///
/// # Errors
///
/// If the counts differ from the dimension or the result would have more than
/// 2^31 pixels.
pub fn wrap_pad<T: Pixel>(image: &Image<T>, lower: &[usize], upper: &[usize]) -> Result<Image<T>> {
    pad_from(
        image,
        lower,
        upper,
        |relative, n| (relative.rem_euclid(n as isize) as usize, 0),
        |value, _| value,
    )
}

/// Pads by repeating the edge pixels, as ITK's
/// `ZeroFluxNeumannPadImageFilter` does. Original pixels keep their positions.
///
/// # Errors
///
/// If the counts differ from the dimension or the result would have more than
/// 2^31 pixels.
pub fn zero_flux_neumann_pad<T: Pixel>(
    image: &Image<T>,
    lower: &[usize],
    upper: &[usize],
) -> Result<Image<T>> {
    pad_from(
        image,
        lower,
        upper,
        |relative, n| (relative.clamp(0, n as isize - 1) as usize, 0),
        |value, _| value,
    )
}
