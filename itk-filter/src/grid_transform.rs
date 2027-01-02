//! Filters that rearrange or resample the pixel grid: the ITK `ITKImageGrid`
//! module.

use itk_core::interpolate::{Interpolation, sample};
use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, PixelType, Result};

use crate::grid_common::{check_len, check_output, generate, geometry, position};

/// Mirrors the pixels along the chosen axes, as ITK's `FlipImageFilter` does,
/// moving the grid. See also [`flip`](crate::flip), which keeps the grid.
///
/// With `flip_about_origin` false, every pixel stays where it is in physical
/// space: the flipped axes point the other way and the origin is at the far
/// end. ITK's default, true, also mirrors the origin: its physical coordinate
/// *j* changes sign for each flipped axis *j*, and the direction is the input's.
/// For an oblique image that is not a mirroring of physical space; it is what
/// ITK computes.
///
/// # Errors
///
/// If `axes` does not have one value for each axis.
pub fn flip_image<T: Pixel>(
    image: &Image<T>,
    axes: &[bool],
    flip_about_origin: bool,
) -> Result<Image<T>> {
    let g = image.geometry();
    let ndim = g.ndim();
    check_len("axes", ndim, axes.len())?;
    let size = g.size4();
    let mut far = [0.0; MAX_DIM];
    for a in 0..ndim {
        if axes[a] {
            far[a] = (size[a] - 1) as f64;
        }
    }
    let mut origin = g.index_to_point(&far);
    let mut direction = g.direction();
    for a in 0..ndim {
        if !axes[a] {
            continue;
        }
        if flip_about_origin {
            origin[a] = -origin[a];
        } else {
            for row in 0..ndim {
                direction[row * ndim + a] = -direction[row * ndim + a];
            }
        }
    }
    let out = geometry(g.size(), g.spacing(), &origin[..ndim], &direction)?;
    let strides = g.strides();
    generate(out, |mut i| {
        for a in 0..ndim {
            if axes[a] {
                i[a] = size[a] - 1 - i[a];
            }
        }
        image.data()[position(&i, &strides)]
    })
}

/// Reorders the axes: output axis *j* is input axis `order[j]`, as in ITK's
/// `PermuteAxesImageFilter`. Every pixel keeps its physical position.
///
/// # Errors
///
/// If `order` is not a permutation of the axes.
pub fn permute_axes<T: Pixel>(image: &Image<T>, order: &[usize]) -> Result<Image<T>> {
    let g = image.geometry();
    let ndim = g.ndim();
    check_len("order", ndim, order.len())?;
    if (0..ndim).any(|a| !order.contains(&a)) {
        return Err(Error::invalid(format!(
            "{order:?} is not a permutation of the {ndim} axes"
        )));
    }
    let size: Vec<usize> = order.iter().map(|&a| g.size()[a]).collect();
    let spacing: Vec<f64> = order.iter().map(|&a| g.spacing()[a]).collect();
    let direction: Vec<f64> = (0..ndim)
        .flat_map(|r| order.iter().map(move |&c| (r, c)))
        .map(|(r, c)| g.direction_at(r, c))
        .collect();
    let out = geometry(&size, &spacing, g.origin(), &direction)?;
    let strides = g.strides();
    generate(out, |i| {
        let offset: usize = (0..ndim).map(|j| i[j] * strides[order[j]]).sum();
        image.data()[offset]
    })
}

/// Moves pixels by `shift` positions along each axis, wrapping round, as ITK's
/// `CyclicShiftImageFilter` does: the pixel at `i` goes to `i + shift`. The
/// grid does not change.
///
/// # Errors
///
/// If `shift` does not have one value for each axis.
pub fn cyclic_shift<T: Pixel>(image: &Image<T>, shift: &[isize]) -> Result<Image<T>> {
    let g = image.geometry();
    let ndim = g.ndim();
    check_len("shift", ndim, shift.len())?;
    let size = g.size4();
    let mut back = [0usize; MAX_DIM];
    for a in 0..ndim {
        // A size is at most isize::MAX, so the remainder fits either way.
        let forward = shift[a].rem_euclid(size[a] as isize) as usize;
        back[a] = size[a] - forward;
    }
    let strides = g.strides();
    generate(g.clone(), |mut i| {
        for a in 0..ndim {
            i[a] = (i[a] + back[a]) % size[a];
        }
        image.data()[position(&i, &strides)]
    })
}

/// Takes `lower` pixels off the start of each axis and `upper` off its end, as
/// ITK's `CropImageFilter` does. Pixels keep their physical positions. ITK
/// also keeps a non-zero start index, which an [`Image`] does not have.
///
/// # Errors
///
/// If the counts differ from the dimension or nothing would be left.
pub fn crop<T: Pixel>(image: &Image<T>, lower: &[usize], upper: &[usize]) -> Result<Image<T>> {
    let g = image.geometry();
    check_len("lower", g.ndim(), lower.len())?;
    check_len("upper", g.ndim(), upper.len())?;
    let size = (0..g.ndim())
        .map(|a| g.size()[a].checked_sub(lower[a])?.checked_sub(upper[a]))
        .collect::<Option<Vec<_>>>()
        .filter(|size| !size.contains(&0))
        .ok_or_else(|| {
            Error::invalid(format!(
                "cropping {lower:?} and {upper:?} leaves nothing of size {:?}",
                g.size()
            ))
        })?;
    crate::region_of_interest(image, lower, &size)
}

/// Keeps every `factors[a]`-th pixel along axis `a`, as ITK's
/// `ShrinkImageFilter` does. There is no smoothing; see
/// [`bin_shrink`](crate::bin_shrink) for averaging.
///
/// An axis of *n* pixels keeps `max(n / f, 1)`. The grid is centred on the
/// input's centre, and the pixel taken is the one nearest the output position,
/// the higher one on a tie. A tie is decided exactly here. ITK decides it
/// through physical coordinates, where rounding error picks either neighbour,
/// so on a tie it can differ even for an axis-aligned image.
///
/// # Errors
///
/// If the count differs from the dimension or a factor is zero.
pub fn shrink<T: Pixel>(image: &Image<T>, factors: &[usize]) -> Result<Image<T>> {
    let g = image.geometry();
    let ndim = g.ndim();
    check_len("factors", ndim, factors.len())?;
    if factors.contains(&0) {
        return Err(Error::invalid("a shrink factor must be at least 1"));
    }
    let size: Vec<usize> = (0..ndim)
        .map(|a| (g.size()[a] / factors[a]).max(1))
        .collect();
    let mut corner = [0.0; MAX_DIM];
    let mut first = [0usize; MAX_DIM];
    let mut step = [0usize; MAX_DIM];
    for a in 0..ndim {
        // With one output pixel the step never counts, however large it is.
        step[a] = if size[a] == 1 { 0 } else { factors[a] };
        let span = (size[a] - 1) * step[a];
        corner[a] = (g.size()[a] - 1 - span) as f64 / 2.0;
        first[a] = (g.size()[a] - span) / 2;
        first[a] = first[a].min(g.size()[a] - 1);
    }
    let spacing: Vec<f64> = (0..ndim)
        .map(|a| g.spacing()[a] * factors[a] as f64)
        .collect();
    let origin = g.index_to_point(&corner);
    let out = geometry(&size, &spacing, &origin[..ndim], &g.direction())?;
    let strides = g.strides();
    generate(out, |i| {
        let offset: usize = (0..ndim)
            .map(|a| (first[a] + i[a] * step[a]) * strides[a])
            .sum();
        image.data()[offset]
    })
}

/// Enlarges each axis by a whole factor, interpolating, as ITK's
/// `ExpandImageFilter` does. The outer edges of the image stay put, and past the
/// outermost pixel centres the edge value is repeated.
///
/// ITK uses linear interpolation unless given another. Integer results are
/// rounded to nearest, where ITK truncates them.
///
/// # Errors
///
/// If the count differs from the dimension, a factor is zero, or the result
/// would have more than 2^31 pixels.
pub fn expand<T: Pixel>(
    image: &Image<T>,
    factors: &[usize],
    interpolation: Interpolation,
) -> Result<Image<T>> {
    let g = image.geometry();
    let ndim = g.ndim();
    check_len("factors", ndim, factors.len())?;
    if factors.contains(&0) {
        return Err(Error::invalid("an expand factor must be at least 1"));
    }
    let size = (0..ndim)
        .map(|a| g.size()[a].checked_mul(factors[a]))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| Error::invalid("expanded size is too large"))?;
    check_output(&size)?;
    let mut corner = [0.0; MAX_DIM];
    let mut spacing = [0.0; MAX_DIM];
    for a in 0..ndim {
        corner[a] = 0.5 / factors[a] as f64 - 0.5;
        spacing[a] = g.spacing()[a] / factors[a] as f64;
    }
    let origin = g.index_to_point(&corner);
    let out = geometry(&size, &spacing[..ndim], &origin[..ndim], &g.direction())?;
    // The input index of output pixel `i` along an axis is (2i + 1 - f) / 2f.
    let whole = interpolation == Interpolation::Linear
        && !matches!(T::TYPE, PixelType::F32 | PixelType::F64);
    generate(out, |i| {
        if whole {
            return T::from_f64(expanded(image, factors, i));
        }
        let mut at = [0.0; MAX_DIM];
        for a in 0..ndim {
            let x = (2 * i[a] + 1) as f64 / (2 * factors[a]) as f64 - 0.5;
            at[a] = x.clamp(0.0, (g.size()[a] - 1) as f64);
        }
        sample(image, &at, interpolation).map_or_else(T::default, T::from_f64)
    })
}

/// Linear interpolation for [`expand`] with whole-numbered weights, so that an
/// integer image's value half way between two integers rounds as it should.
fn expanded<T: Pixel>(image: &Image<T>, factors: &[usize], index: [usize; MAX_DIM]) -> f64 {
    let g = image.geometry();
    let (ndim, strides) = (g.ndim(), g.strides());
    let mut low = [0usize; MAX_DIM];
    let mut weight = [0usize; MAX_DIM];
    let mut step = [1usize; MAX_DIM];
    for a in 0..ndim {
        step[a] = 2 * factors[a];
        let last = (g.size()[a] - 1) * step[a];
        let at = (2 * index[a] + 1).saturating_sub(factors[a]).min(last);
        (low[a], weight[a]) = (at / step[a], at % step[a]);
    }
    let mut sum = 0.0;
    for corner in 0..1usize << ndim {
        let mut share = 1.0;
        let mut offset = 0;
        for a in 0..ndim {
            let upper = corner >> a & 1;
            share *= if upper == 1 {
                weight[a]
            } else {
                step[a] - weight[a]
            } as f64;
            offset += (low[a] + upper) * strides[a];
        }
        // A corner past the end has no share.
        if share > 0.0 {
            sum += share * image.data()[offset].to_f64();
        }
    }
    sum / step.iter().map(|&s| s as f64).product::<f64>()
}

/// What [`change_information`] replaces. Fields left `None` keep the input's
/// values.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChangeInformation<'a> {
    /// New spacing.
    pub spacing: Option<&'a [f64]>,
    /// New origin.
    pub origin: Option<&'a [f64]>,
    /// New direction, row-major.
    pub direction: Option<&'a [f64]>,
    /// Then move the origin so that the centre of the image is at physical
    /// zero.
    pub center_image: bool,
}

/// Replaces the spacing, origin, or direction without touching the pixels, as
/// ITK's `ChangeInformationImageFilter` does. Copy a reference image's values
/// into the options to do what ITK's `UseReferenceImage` does. ITK can also
/// shift the start index, which an [`Image`] does not have.
///
/// # Errors
///
/// If a value does not make a valid geometry.
pub fn change_information<T: Pixel>(
    image: &Image<T>,
    change: &ChangeInformation<'_>,
) -> Result<Image<T>> {
    let g = image.geometry();
    let direction = change
        .direction
        .map_or_else(|| g.direction(), <[f64]>::to_vec);
    let mut out = geometry(
        g.size(),
        change.spacing.unwrap_or(g.spacing()),
        change.origin.unwrap_or(g.origin()),
        &direction,
    )?;
    if change.center_image {
        // The centre of the grid at the zero origin, negated.
        out = out.with_origin(&vec![0.0; g.ndim()])?;
        let origin: Vec<f64> = out.center()[..g.ndim()].iter().map(|c| -c).collect();
        out = out.with_origin(&origin)?;
    }
    Image::new(out, image.data().to_vec())
}

/// The physical axis and sense of each letter of an ITK orientation code.
fn letter(c: char) -> Option<(usize, f64)> {
    match c.to_ascii_uppercase() {
        'R' => Some((0, 1.0)),
        'L' => Some((0, -1.0)),
        'A' => Some((1, 1.0)),
        'P' => Some((1, -1.0)),
        'I' => Some((2, 1.0)),
        'S' => Some((2, -1.0)),
        _ => None,
    }
}

/// For each index axis, the physical axis it is closest to and whether it runs
/// the positive way: the largest direction cosine is matched first, then the
/// largest among the axes left.
fn closest_axes(g: &Geometry) -> [(usize, f64); 3] {
    let mut axes = [(0, 1.0); 3];
    let mut used_row = [false; 3];
    let mut used_column = [false; 3];
    for _ in 0..3 {
        let mut best: Option<(f64, usize, usize)> = None;
        for (r, _) in used_row.iter().enumerate().filter(|(_, u)| !**u) {
            for (c, _) in used_column.iter().enumerate().filter(|(_, u)| !**u) {
                let value = g.direction_at(r, c).abs();
                if best.is_none_or(|(b, ..)| value > b) {
                    best = Some((value, r, c));
                }
            }
        }
        if let Some((_, r, c)) = best {
            used_row[r] = true;
            used_column[c] = true;
            axes[c] = (r, 1.0f64.copysign(g.direction_at(r, c)));
        }
    }
    axes
}

/// Reorients a 3D image by permuting and reversing its axes, as ITK's
/// `OrientImageFilter` does with `UseImageDirection` on. No pixel is
/// interpolated or moves in physical space.
///
/// `orientation` is an ITK coordinate orientation code: three letters, one of
/// `R`/`L`, `A`/`P`, and `I`/`S` for the three index axes in turn, each naming the
/// side the axis **starts from**. So `"RAI"` asks for the identity direction in
/// LPS space. Software that names the side an axis runs **towards**, such as
/// NiBabel or 3D Slicer, calls that `LPS`.
///
/// An oblique image stays oblique: the axes are matched to the nearest physical
/// ones.
///
/// # Errors
///
/// If the image is not 3D or the code is not valid.
pub fn orient_image<T: Pixel>(image: &Image<T>, orientation: &str) -> Result<Image<T>> {
    let g = image.geometry();
    if g.ndim() != 3 {
        return Err(Error::invalid("orientation is defined for 3D images"));
    }
    let wanted: Option<Vec<(usize, f64)>> = orientation.chars().map(letter).collect();
    let wanted = wanted
        .filter(|w| w.len() == 3 && (0..3).all(|r| w.iter().any(|&(a, _)| a == r)))
        .ok_or_else(|| {
            Error::invalid(format!(
                "{orientation:?} is not an orientation code such as RAI"
            ))
        })?;
    let have = closest_axes(g);
    let mut order = [0; 3];
    let mut reverse = [false; 3];
    for (j, &(row, sense)) in wanted.iter().enumerate() {
        for (a, &(r, s)) in have.iter().enumerate() {
            if r == row {
                order[j] = a;
                reverse[j] = s * sense < 0.0;
            }
        }
    }
    flip_image(&permute_axes(image, &order)?, &reverse, false)
}

/// Samples `image` at each point of the displacement field's grid, moved by the
/// displacement there, as ITK's `WarpImageFilter` does when its output takes
/// the field's geometry. `field` holds one image for each component of the
/// displacement, in physical units. Points outside the input get
/// `edge_padding`.
///
/// ITK can also warp onto a grid other than the field's; resample the field
/// first for that. Integer results are rounded to nearest, where ITK truncates
/// them.
///
/// # Errors
///
/// If there is not one component for each axis, or the components do not share
/// a grid.
pub fn warp<T: Pixel, D: Pixel>(
    image: &Image<T>,
    field: &[Image<D>],
    interpolation: Interpolation,
    edge_padding: T,
) -> Result<Image<T>> {
    let g = image.geometry();
    let ndim = g.ndim();
    check_len("displacement field", ndim, field.len())?;
    let grid = field
        .first()
        .map(Image::geometry)
        .filter(|grid| grid.ndim() == ndim)
        .ok_or_else(|| Error::invalid("image and displacement field dimensions differ"))?;
    if !field.iter().all(|c| grid.same_grid(c.geometry())) {
        return Err(Error::invalid(
            "the displacement components do not share a grid",
        ));
    }
    let strides = grid.strides();
    generate(grid.clone(), |i| {
        let offset = position(&i, &strides);
        let mut point = grid.index_to_point(&i.map(|v| v as f64));
        for (p, component) in point.iter_mut().zip(field) {
            *p += component.data()[offset].to_f64();
        }
        sample(image, &g.point_to_index(&point), interpolation).map_or(edge_padding, T::from_f64)
    })
}
