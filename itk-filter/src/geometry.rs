use itk_core::interpolate::{Interpolation, sample};
use itk_core::transform::Affine;
use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, PixelType, Result};

/// The most pixels a filter will produce from a smaller image. A mistyped
/// spacing or padding can otherwise ask for more memory than a machine has.
const PIXEL_LIMIT: usize = 1 << 31;

fn check_output(size: &[usize]) -> Result<()> {
    size.iter()
        .try_fold(1usize, |n, &s| n.checked_mul(s))
        .filter(|&n| n <= PIXEL_LIMIT)
        .map(|_| ())
        .ok_or_else(|| {
            Error::invalid(format!(
                "the result would be too large: {size:?} is more than {PIXEL_LIMIT} pixels"
            ))
        })
}

/// A geometry with a new size whose pixel zero is at `index` of `source`, with
/// the same direction and the given spacing.
fn regrid(source: &Geometry, size: &[usize], index: &[f64], spacing: &[f64]) -> Result<Geometry> {
    let origin = source.index_to_point(index);
    Geometry::new(size)?
        .with_spacing(spacing)?
        .with_origin(&origin[..source.ndim()])?
        .with_direction(&source.direction())
}

fn check_count(image_ndim: usize, values: usize, what: &str) -> Result<()> {
    if image_ndim == values {
        Ok(())
    } else {
        Err(Error::invalid(format!(
            "{what} needs {image_ndim} values, got {values}"
        )))
    }
}

/// Crops to the box that starts at `start` and has `size` pixels. Pixels keep
/// their physical positions.
///
/// # Errors
///
/// If the box does not lie inside the image.
pub fn region_of_interest<T: Pixel>(
    image: &Image<T>,
    start: &[usize],
    size: &[usize],
) -> Result<Image<T>> {
    let g = image.geometry();
    check_count(g.ndim(), start.len(), "start")?;
    check_count(g.ndim(), size.len(), "size")?;
    let outside = (0..g.ndim()).any(|a| {
        start[a]
            .checked_add(size[a])
            .is_none_or(|end| end > g.size()[a])
    });
    if outside {
        return Err(Error::invalid(format!(
            "region {start:?} + {size:?} is outside size {:?}",
            g.size()
        )));
    }
    let index: Vec<f64> = start.iter().map(|&s| s as f64).collect();
    let geometry = regrid(g, size, &index, g.spacing())?;
    let strides = g.strides();
    Image::from_fn(geometry, |i| {
        let offset: usize = (0..start.len())
            .map(|a| (start[a] + i[a]) * strides[a])
            .sum();
        image.data()[offset]
    })
}

/// Surrounds the image with `value`. Original pixels keep their positions.
///
/// # Errors
///
/// If the counts differ from the dimension, or the result would have more than
/// 2^31 pixels.
pub fn pad<T: Pixel>(
    image: &Image<T>,
    lower: &[usize],
    upper: &[usize],
    value: T,
) -> Result<Image<T>> {
    let g = image.geometry();
    check_count(g.ndim(), lower.len(), "lower")?;
    check_count(g.ndim(), upper.len(), "upper")?;
    let size = (0..g.ndim())
        .map(|a| g.size()[a].checked_add(lower[a])?.checked_add(upper[a]))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| Error::invalid("padded size is too large"))?;
    check_output(&size)?;
    let index: Vec<f64> = lower.iter().map(|&l| -(l as f64)).collect();
    let geometry = regrid(g, &size, &index, g.spacing())?;
    Image::from_fn(geometry, |i| {
        let mut inner = [0usize; MAX_DIM];
        for a in 0..lower.len() {
            match i[a].checked_sub(lower[a]) {
                Some(v) if v < g.size()[a] => inner[a] = v,
                _ => return value,
            }
        }
        image.get(&inner[..lower.len()]).unwrap_or(value)
    })
}

/// Mirrors the pixels along one axis. The grid stays where it is, so anatomy is
/// mirrored in physical space. ITK's `FlipImageFilter` moves the grid instead.
///
/// # Errors
///
/// If the axis does not exist.
pub fn flip<T: Pixel>(image: &Image<T>, axis: usize) -> Result<Image<T>> {
    let g = image.geometry();
    if axis >= g.ndim() {
        return Err(Error::invalid(format!("no axis {axis}")));
    }
    let n = g.size()[axis];
    let strides = g.strides();
    Image::from_fn(g.clone(), |mut i| {
        i[axis] = n - 1 - i[axis];
        let offset: usize = i.iter().zip(strides).map(|(i, s)| i * s).sum();
        image.data()[offset]
    })
}

/// Downsamples by averaging blocks of `factors` pixels. Incomplete blocks at
/// the far edge are dropped. An integer mean is rounded to nearest, a half
/// upwards, as ITK's `BinShrinkImageFilter` does.
///
/// # Errors
///
/// If a factor is zero or larger than its axis.
pub fn bin_shrink<T: Pixel>(image: &Image<T>, factors: &[usize]) -> Result<Image<T>> {
    let g = image.geometry();
    let ndim = g.ndim();
    check_count(ndim, factors.len(), "factors")?;
    if (0..ndim).any(|a| factors[a] == 0 || factors[a] > g.size()[a]) {
        return Err(Error::invalid(format!(
            "shrink factors {factors:?} for size {:?}",
            g.size()
        )));
    }
    let size: Vec<usize> = (0..ndim).map(|a| g.size()[a] / factors[a]).collect();
    let centre: Vec<f64> = factors.iter().map(|&f| (f - 1) as f64 / 2.0).collect();
    let spacing: Vec<f64> = (0..ndim)
        .map(|a| g.spacing()[a] * factors[a] as f64)
        .collect();
    let geometry = regrid(g, &size, &centre, &spacing)?;
    let block: usize = factors.iter().product();
    let strides = g.strides();
    Image::from_fn(geometry, |i| {
        let mut sum = 0.0;
        for k in 0..block {
            let mut rest = k;
            let mut offset = 0;
            for a in 0..ndim {
                offset += (i[a] * factors[a] + rest % factors[a]) * strides[a];
                rest /= factors[a];
            }
            sum += image.data()[offset].to_f64();
        }
        let mean = sum / block as f64;
        // ITK rounds a half upwards, below zero too.
        match T::TYPE {
            PixelType::F32 | PixelType::F64 => T::from_f64(mean),
            _ => T::from_f64((mean + 0.5).floor()),
        }
    })
}

/// The grid left after removing one axis. The in-plane direction is the
/// matching submatrix, or identity when that is degenerate.
fn collapse(g: &Geometry, axis: usize, index: usize) -> Result<Geometry> {
    let ndim = g.ndim();
    if axis >= ndim || ndim < 2 {
        return Err(Error::invalid(format!("no axis {axis} to remove")));
    }
    let keep: Vec<usize> = (0..ndim).filter(|&a| a != axis).collect();
    let mut at = [0.0; MAX_DIM];
    at[axis] = index as f64;
    let point = g.index_to_point(&at);
    let pick = |v: &[f64]| keep.iter().map(|&a| v[a]).collect::<Vec<_>>();
    let geometry = Geometry::new(&keep.iter().map(|&a| g.size()[a]).collect::<Vec<_>>())?
        .with_spacing(&pick(g.spacing()))?
        .with_origin(&pick(&point))?;
    let direction: Vec<f64> = keep
        .iter()
        .flat_map(|&r| keep.iter().map(move |&c| (r, c)))
        .map(|(r, c)| g.direction_at(r, c))
        .collect();
    Ok(geometry
        .clone()
        .with_direction(&direction)
        .unwrap_or(geometry))
}

fn insert(index: [usize; MAX_DIM], axis: usize, value: usize) -> [usize; MAX_DIM] {
    let mut full = [0; MAX_DIM];
    let mut k = 0;
    for (a, f) in full.iter_mut().enumerate() {
        if a == axis {
            *f = value;
        } else {
            *f = index[k];
            k += 1;
        }
    }
    full
}

/// One slice, with the dimension reduced by one. The origin is where the
/// slice's first pixel is, along the kept axes; ITK's `ExtractImageFilter` keeps
/// the volume's origin, so the two differ for oblique volumes.
///
/// # Errors
///
/// If the axis or slice does not exist.
pub fn extract_slice<T: Pixel>(image: &Image<T>, axis: usize, index: usize) -> Result<Image<T>> {
    let g = image.geometry();
    if g.size().get(axis).is_none_or(|&n| index >= n) {
        return Err(Error::invalid(format!("no slice {index} on axis {axis}")));
    }
    let strides = g.strides();
    Image::from_fn(collapse(g, axis, index)?, |i| {
        let full = insert(i, axis, index);
        let offset: usize = full.iter().zip(strides).map(|(i, s)| i * s).sum();
        image.data()[offset]
    })
}

/// The largest value along one axis, with the dimension reduced by one.
///
/// # Errors
///
/// If the axis does not exist.
pub fn maximum_intensity_projection<T: Pixel>(image: &Image<T>, axis: usize) -> Result<Image<T>> {
    let g = image.geometry();
    let n = *g
        .size()
        .get(axis)
        .ok_or_else(|| Error::invalid(format!("no axis {axis}")))?;
    let strides = g.strides();
    Image::from_fn(collapse(g, axis, 0)?, |i| {
        let full = insert(i, axis, 0);
        let start: usize = full.iter().zip(strides).map(|(i, s)| i * s).sum();
        (1..n)
            .map(|k| image.data()[start + k * strides[axis]])
            .fold(image.data()[start], |a, b| if b > a { b } else { a })
    })
}

/// Samples `image` onto `reference`'s grid. `transform` maps output points to
/// input points, as in ITK's `ResampleImageFilter`. Points outside the input
/// get `default_value`. Integer results are rounded to nearest, where ITK
/// truncates them.
///
/// # Errors
///
/// If the dimensions of the image, grid, and transform differ.
pub fn resample<T: Pixel>(
    image: &Image<T>,
    reference: &Geometry,
    transform: &Affine,
    interpolation: Interpolation,
    default_value: T,
) -> Result<Image<T>> {
    let g = image.geometry();
    if g.ndim() != reference.ndim() || g.ndim() != transform.ndim {
        return Err(Error::invalid(
            "image, reference, and transform dimensions differ",
        ));
    }
    Image::from_fn(reference.clone(), |i| {
        let point = reference.index_to_point(&i.map(|v| v as f64));
        let index = g.point_to_index(&transform.apply(&point));
        sample(image, &index, interpolation).map_or(default_value, T::from_f64)
    })
}

/// Resamples to a new spacing, keeping the origin, direction, and physical extent.
/// Where the new grid reaches past the old one, the edge is repeated; ITK's
/// `ResampleImageFilter` would give its default value there.
///
/// # Errors
///
/// If the spacing is not positive, or the result would have more than 2^31
/// pixels.
pub fn resample_spacing<T: Pixel>(
    image: &Image<T>,
    spacing: &[f64],
    interpolation: Interpolation,
) -> Result<Image<T>> {
    let g = image.geometry();
    check_count(g.ndim(), spacing.len(), "spacing")?;
    if !spacing.iter().all(|s| s.is_finite() && *s > 0.0) {
        return Err(Error::invalid("spacing must be positive"));
    }
    let size: Vec<usize> = (0..g.ndim())
        .map(|a| {
            (g.size()[a] as f64 * g.spacing()[a] / spacing[a])
                .round()
                .max(1.0) as usize
        })
        .collect();
    check_output(&size)?;
    let reference = regrid(g, &size, &vec![0.0; g.ndim()], spacing)?;
    // A new grid can reach past the old one by part of a pixel: repeat the edge.
    let limit = g.size4();
    let identity = Affine::identity(g.ndim());
    Image::from_fn(reference.clone(), |i| {
        let point = reference.index_to_point(&i.map(|v| v as f64));
        let mut index = g.point_to_index(&identity.apply(&point));
        for a in 0..g.ndim() {
            index[a] = index[a].clamp(0.0, (limit[a] - 1) as f64);
        }
        sample(image, &index, interpolation).map_or_else(T::default, T::from_f64)
    })
}
