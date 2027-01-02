//! Filters that put images together: ITK's tile, join series, paste, slice by
//! slice, compose, and interpolate filters.

use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, Result};

use crate::grid_common::{check_len, check_output, generate, geometry, position};

/// The most tiles along one axis of a layout.
const TILE_LIMIT: usize = 1 << 20;

/// The geometry of `first` with more axes, each with unit spacing, zero origin,
/// and its own direction.
fn extended(
    first: &Geometry,
    size: &[usize],
    added_spacing: f64,
    added_origin: f64,
) -> Result<Geometry> {
    let (ndim, old) = (size.len(), first.ndim());
    let mut spacing = first.spacing().to_vec();
    let mut origin = first.origin().to_vec();
    spacing.resize(ndim, added_spacing);
    origin.resize(ndim, added_origin);
    let direction: Vec<f64> = (0..ndim)
        .flat_map(|r| (0..ndim).map(move |c| (r, c)))
        .map(|(r, c)| {
            if r < old && c < old {
                first.direction_at(r, c)
            } else {
                f64::from(u8::from(r == c))
            }
        })
        .collect();
    geometry(size, &spacing, &origin, &direction)
}

/// Lays images out in a grid, as ITK's `TileImageFilter` does.
///
/// `layout` gives the number of tiles along each output axis, and may have more
/// axes than the inputs. A 0 in the last place means as many as needed. The
/// first axis of the layout varies fastest. Each row and column is as large as
/// the largest image in it (1 pixel if it holds none), and uncovered pixels get
/// `default_value`.
///
/// As in ITK, the result has the first image's spacing and origin and an
/// **identity direction**, whatever the inputs' directions are. Unlike ITK,
/// which drops them, more images than the layout holds are an error.
///
/// # Errors
///
/// If there are no images, their dimensions differ, the layout is not usable,
/// or the result would have more than 2^31 pixels.
pub fn tile<T: Pixel>(
    images: &[&Image<T>],
    layout: &[usize],
    default_value: T,
) -> Result<Image<T>> {
    let first = images
        .first()
        .ok_or_else(|| Error::invalid("there are no images to tile"))?
        .geometry();
    let ndim = layout.len();
    if images.iter().any(|i| i.geometry().ndim() != first.ndim()) {
        return Err(Error::invalid("the images differ in dimension"));
    }
    if ndim < first.ndim() || ndim > MAX_DIM {
        return Err(Error::invalid(format!(
            "layout {layout:?} needs from {} to {MAX_DIM} values",
            first.ndim()
        )));
    }
    let mut counts = [1usize; MAX_DIM];
    counts[..ndim].copy_from_slice(layout);
    let last = ndim - 1;
    if counts[..last].contains(&0) || counts.iter().any(|&n| n > TILE_LIMIT) {
        return Err(Error::invalid(format!(
            "layout {layout:?}: only the last value may be 0, and none may exceed {TILE_LIMIT}"
        )));
    }
    let before = counts[..last]
        .iter()
        .try_fold(1usize, |n, &c| n.checked_mul(c))
        .ok_or_else(|| Error::invalid("the layout is too large"))?;
    if counts[last] == 0 {
        counts[last] = images.len().div_ceil(before);
    } else if before
        .checked_mul(counts[last])
        .is_some_and(|cells| images.len() > cells)
    {
        return Err(Error::invalid(format!(
            "{} images do not fit in layout {layout:?}",
            images.len()
        )));
    }
    // Where each row and column of tiles starts, and the output size.
    let mut sizes: [Vec<usize>; MAX_DIM] = std::array::from_fn(|a| vec![0; counts[a]]);
    let mut place = [0usize; MAX_DIM];
    for image in images {
        let size = image.geometry().size4();
        for a in 0..MAX_DIM {
            sizes[a][place[a]] = sizes[a][place[a]].max(size[a]);
        }
        for a in 0..MAX_DIM {
            place[a] += 1;
            if place[a] < counts[a] {
                break;
            }
            place[a] = 0;
        }
    }
    let mut starts: [Vec<usize>; MAX_DIM] = Default::default();
    let mut size = [1usize; MAX_DIM];
    for a in 0..MAX_DIM {
        let mut at = 0usize;
        for &s in &sizes[a] {
            starts[a].push(at);
            at = at
                .checked_add(s.max(1))
                .ok_or_else(|| Error::invalid("the layout is too large"))?;
        }
        size[a] = at;
    }
    check_output(&size)?;
    let mut spacing = first.spacing().to_vec();
    let mut origin = first.origin().to_vec();
    spacing.resize(ndim, 1.0);
    origin.resize(ndim, 0.0);
    // The direction is left at identity.
    let out = Geometry::new(&size[..ndim])?
        .with_spacing(&spacing)?
        .with_origin(&origin)?;
    generate(out, |i| {
        let mut local = [0usize; MAX_DIM];
        let mut cell = 0;
        let mut stride = 1;
        for a in 0..MAX_DIM {
            let k = starts[a].partition_point(|&start| start <= i[a]) - 1;
            local[a] = i[a] - starts[a][k];
            cell += k * stride;
            stride *= counts[a];
        }
        images
            .get(cell)
            .filter(|image| {
                let size = image.geometry().size4();
                local.iter().zip(size).all(|(&l, s)| l < s)
            })
            .map_or(default_value, |image| {
                image.data()[position(&local, &image.geometry().strides())]
            })
    })
}

/// Copies same-sized images one after another into a buffer.
fn concatenate<T: Pixel>(images: &[&Image<T>]) -> Result<Vec<T>> {
    let len = images.iter().map(|i| i.data().len()).sum();
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| Error::invalid(format!("cannot allocate {len} pixels")))?;
    for image in images {
        data.extend_from_slice(image.data());
    }
    Ok(data)
}

/// The grid shared by all the images.
fn shared_grid<'a, T: Pixel>(images: &[&'a Image<T>]) -> Result<&'a Geometry> {
    let first = images
        .first()
        .ok_or_else(|| Error::invalid("there are no images to join"))?
        .geometry();
    if images.iter().all(|i| first.same_grid(i.geometry())) {
        Ok(first)
    } else {
        Err(Error::invalid(
            "the images do not occupy the same physical grid",
        ))
    }
}

/// Stacks images along a new last axis, as ITK's `JoinSeriesImageFilter` does.
/// ITK's default `spacing` is 1 and `origin` 0.
///
/// # Errors
///
/// If the images do not share a grid, are already 4D, or the result would have
/// more than 2^31 pixels.
pub fn join_series<T: Pixel>(images: &[&Image<T>], spacing: f64, origin: f64) -> Result<Image<T>> {
    let first = shared_grid(images)?;
    if first.ndim() == MAX_DIM {
        return Err(Error::unsupported("a fifth axis"));
    }
    let mut size = first.size().to_vec();
    size.push(images.len());
    check_output(&size)?;
    let out = extended(first, &size, spacing, origin)?;
    Image::new(out, concatenate(images)?)
}

/// Interleaves images into one with a new first axis: index `(c, i, j, ..)` is
/// pixel `(i, j, ..)` of image `c`.
///
/// This is the memory layout of the vector image that ITK's
/// `ComposeImageFilter` makes. An [`Image`] holds scalars, so the component
/// becomes an axis, with unit spacing, zero origin, and its own direction.
///
/// # Errors
///
/// If the images do not share a grid, are already 4D, or the result would have
/// more than 2^31 pixels.
pub fn interleave<T: Pixel>(images: &[&Image<T>]) -> Result<Image<T>> {
    let first = shared_grid(images)?;
    let old = first.ndim();
    if old == MAX_DIM {
        return Err(Error::unsupported("a fifth axis"));
    }
    let ndim = old + 1;
    let mut size = vec![images.len()];
    size.extend_from_slice(first.size());
    let mut spacing = vec![1.0];
    spacing.extend_from_slice(first.spacing());
    let mut origin = vec![0.0];
    origin.extend_from_slice(first.origin());
    let direction: Vec<f64> = (0..ndim)
        .flat_map(|r| (0..ndim).map(move |c| (r, c)))
        .map(|(r, c)| {
            if r > 0 && c > 0 {
                first.direction_at(r - 1, c - 1)
            } else {
                f64::from(u8::from(r == c))
            }
        })
        .collect();
    let out = geometry(&size, &spacing, &origin, &direction)?;
    let components = images.len();
    generate(out, |i| {
        let mut offset = 0;
        let mut stride = 1;
        for a in 0..old {
            offset += i[a + 1] * stride;
            stride *= first.size()[a];
        }
        images[i[0].min(components - 1)].data()[offset]
    })
}

/// Blends two images on one grid: `a + distance * (b - a)`, as ITK's
/// `InterpolateImageFilter` does with linear interpolation. Integer results are
/// rounded to nearest, where ITK truncates them.
///
/// # Errors
///
/// If the images do not share a grid or `distance` is outside 0 to 1.
pub fn interpolate_images<T: Pixel>(a: &Image<T>, b: &Image<T>, distance: f64) -> Result<Image<T>> {
    if !(0.0..=1.0).contains(&distance) {
        return Err(Error::invalid("the distance must be from 0 to 1"));
    }
    a.zip_map(b, |x, y| {
        let (x, y) = (x.to_f64(), y.to_f64());
        T::from_f64((1.0 - distance) * x + distance * y)
    })
}

/// A box to copy from and where it goes. An index may be negative or past the
/// end; what falls outside the destination is dropped.
fn paste_box<T: Pixel>(
    destination: &Image<T>,
    size: [usize; MAX_DIM],
    at: &[isize],
    value: impl Fn(&[usize; MAX_DIM]) -> T + Sync,
) -> Result<Image<T>> {
    let g = destination.geometry();
    let strides = g.strides();
    generate(g.clone(), |i| {
        let mut inside = [0usize; MAX_DIM];
        for a in 0..g.ndim() {
            let relative = (i[a] as isize).checked_sub(at[a]);
            match relative.and_then(|r| usize::try_from(r).ok()) {
                Some(r) if r < size[a] => inside[a] = r,
                _ => return destination.data()[position(&i, &strides)],
            }
        }
        value(&inside)
    })
}

/// Copies a box of `source` into a copy of `destination`, as ITK's
/// `PasteImageFilter` does. The box starts at `source_start`, has
/// `source_size` pixels, and lands at `destination_index`; what falls outside
/// the destination is dropped. The result has the destination's grid.
///
/// A source with fewer axes than the destination fills the destination axes that
/// `skip_axes` does not mark, in order, and is one pixel thick along the marked
/// ones. An empty `skip_axes` is ITK's default: the last axes are skipped.
///
/// # Errors
///
/// If the box is not inside the source, the counts differ from the dimensions,
/// or `skip_axes` does not mark one axis for each that the source lacks.
pub fn paste<T: Pixel>(
    destination: &Image<T>,
    source: &Image<T>,
    source_start: &[usize],
    source_size: &[usize],
    destination_index: &[isize],
    skip_axes: &[bool],
) -> Result<Image<T>> {
    let (d, s) = (destination.geometry(), source.geometry());
    check_len("source start", s.ndim(), source_start.len())?;
    check_len("source size", s.ndim(), source_size.len())?;
    check_len("destination index", d.ndim(), destination_index.len())?;
    if s.ndim() > d.ndim() {
        return Err(Error::invalid(
            "the source has more axes than the destination",
        ));
    }
    let outside = (0..s.ndim()).any(|a| {
        source_start[a]
            .checked_add(source_size[a])
            .is_none_or(|end| end > s.size()[a])
    });
    if outside {
        return Err(Error::invalid(format!(
            "region {source_start:?} + {source_size:?} is outside size {:?}",
            s.size()
        )));
    }
    let skipped: Vec<bool> = if skip_axes.is_empty() {
        (0..d.ndim()).map(|a| a >= s.ndim()).collect()
    } else {
        skip_axes.to_vec()
    };
    check_len("skip axes", d.ndim(), skipped.len())?;
    let used: Vec<usize> = (0..d.ndim()).filter(|&a| !skipped[a]).collect();
    check_len("axes not skipped", s.ndim(), used.len())?;
    let mut size = [1usize; MAX_DIM];
    for (k, &a) in used.iter().enumerate() {
        size[a] = source_size[k];
    }
    let strides = s.strides();
    paste_box(destination, size, destination_index, |inside| {
        let offset: usize = used
            .iter()
            .enumerate()
            .map(|(k, &a)| (source_start[k] + inside[a]) * strides[k])
            .sum();
        source.data()[offset]
    })
}

/// Fills a box of `size` pixels at `destination_index` with `value`, as ITK's
/// `PasteImageFilter` does with a constant input. What falls outside the image
/// is dropped.
///
/// # Errors
///
/// If the counts differ from the dimension.
pub fn paste_constant<T: Pixel>(
    destination: &Image<T>,
    value: T,
    size: &[usize],
    destination_index: &[isize],
) -> Result<Image<T>> {
    let ndim = destination.geometry().ndim();
    check_len("size", ndim, size.len())?;
    check_len("destination index", ndim, destination_index.len())?;
    let mut all = [1usize; MAX_DIM];
    all[..ndim].copy_from_slice(size);
    paste_box(destination, all, destination_index, |_| value)
}

/// Runs a filter on each slice across `axis` and stacks the results, as ITK's
/// `SliceBySliceImageFilter` does. The filter sees each slice as
/// [`extract_slice`](crate::extract_slice) gives it and must return one of the
/// same size. The result has the input's grid; the grids of the filtered slices
/// are ignored.
///
/// # Errors
///
/// If the image is 1D, the axis does not exist, the filter fails, or it changes
/// the size.
pub fn slice_by_slice<T: Pixel, U: Pixel>(
    image: &Image<T>,
    axis: usize,
    mut filter: impl FnMut(&Image<T>) -> Result<Image<U>>,
) -> Result<Image<U>> {
    let g = image.geometry();
    if g.ndim() < 2 || axis >= g.ndim() {
        return Err(Error::invalid(format!("no slices across axis {axis}")));
    }
    let mut out = Image::filled(g.clone(), U::default())?;
    let stride = g.strides()[axis];
    let count = g.size()[axis];
    for k in 0..count {
        let slice = crate::extract_slice(image, axis, k)?;
        let result = filter(&slice)?;
        if result.geometry().size() != slice.geometry().size() {
            return Err(Error::invalid("the slice filter changed the size"));
        }
        for (offset, &value) in result.data().iter().enumerate() {
            // Open a gap for the sliced axis in the slice's offset.
            let (low, high) = (offset % stride, offset / stride);
            out.data_mut()[low + stride * (k + count * high)] = value;
        }
    }
    Ok(out)
}
