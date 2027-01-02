//! Distance maps of binary images (ITK module `ITKDistanceMap`).

use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, PixelType, Result};
use itk_filter::for_each_chunk;

use crate::distance_lines::{distance_spacing, map_lines, neighborhood, step_from};

/// Settings of the distance maps. The defaults are ITK's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DistanceMapOptions {
    /// Whether distances inside the object are positive (`InsideIsPositive`).
    /// Only the signed maps use it.
    pub inside_is_positive: bool,
    /// Return squared distances (`SquaredDistance`).
    pub squared_distance: bool,
    /// Measure in millimetres rather than pixels (`UseImageSpacing`).
    pub use_image_spacing: bool,
    /// The value of the background for [`signed_maurer_distance_map`]
    /// (`BackgroundValue`). Every other value is the object.
    pub background_value: f64,
}

impl Default for DistanceMapOptions {
    fn default() -> Self {
        Self {
            inside_is_positive: false,
            squared_distance: false,
            use_image_spacing: true,
            background_value: 0.0,
        }
    }
}

/// No site: the pixel has not been reached.
const NONE: usize = usize::MAX;

/// A squared distance and the buffer position of the nearest site.
#[derive(Clone, Copy)]
pub(crate) struct Nearest {
    pub(crate) squared: f64,
    pub(crate) site: usize,
}

impl Default for Nearest {
    fn default() -> Self {
        Self {
            squared: f64::INFINITY,
            site: NONE,
        }
    }
}

/// The exact Euclidean feature transform: for every pixel, the nearest pixel
/// for which `is_site` holds. One lower envelope of parabolas per line and
/// axis.
pub(crate) fn nearest_sites(
    geometry: &Geometry,
    spacing: [f64; MAX_DIM],
    is_site: impl Fn(usize) -> bool + Sync,
) -> Vec<Nearest> {
    let mut data = vec![Nearest::default(); geometry.len()];
    for_each_chunk(&mut data, |start, chunk| {
        for (k, v) in chunk.iter_mut().enumerate() {
            if is_site(start + k) {
                *v = Nearest {
                    squared: 0.0,
                    site: start + k,
                };
            }
        }
    });
    for (axis, &s) in spacing.iter().enumerate().take(geometry.ndim()) {
        map_lines(&mut data, geometry.size4(), axis, |line, out| {
            envelope(line, out, s);
        });
    }
    data
}

/// One pass of the transform along a line with pixel distance `s`.
fn envelope(line: &[Nearest], out: &mut [Nearest], s: f64) {
    // The parabolas of the envelope: centre, height, and where each starts.
    let mut hull: Vec<(usize, f64, f64)> = Vec::new();
    for (i, v) in line.iter().enumerate() {
        if v.site == NONE {
            continue;
        }
        let x = i as f64 * s;
        let mut from = f64::NEG_INFINITY;
        while let Some(&(j, height, start)) = hull.last() {
            let y = j as f64 * s;
            from = ((v.squared - height) / (x - y) + x + y) / 2.0;
            if from > start {
                break;
            }
            hull.pop();
            from = f64::NEG_INFINITY;
        }
        hull.push((i, v.squared, from));
    }
    if hull.is_empty() {
        out.copy_from_slice(line);
        return;
    }
    let mut k = 0;
    for (i, o) in out.iter_mut().enumerate() {
        let x = i as f64 * s;
        while k + 1 < hull.len() && hull[k + 1].2 < x {
            k += 1;
        }
        let (j, height, _) = hull[k];
        let d = (i as f64 - j as f64) * s;
        *o = Nearest {
            squared: height + d * d,
            site: line[j].site,
        };
    }
}

/// The object pixels that touch the background, counting diagonal neighbours.
/// The outside of the image is not background.
pub(crate) fn contour(geometry: &Geometry, object: &[bool]) -> Vec<bool> {
    let steps = neighborhood(geometry.ndim(), geometry.ndim());
    let size = geometry.size4();
    let strides = geometry.strides();
    let mut out = vec![false; geometry.len()];
    for_each_chunk(&mut out, |start, chunk| {
        for (k, v) in chunk.iter_mut().enumerate() {
            let offset = start + k;
            if object[offset] {
                let index = geometry.index_of(offset);
                *v = steps.iter().any(|step| {
                    step_from(&index, step, &size, &strides).is_some_and(|q| !object[q])
                });
            }
        }
    });
    out
}

/// The signed Euclidean distance to the boundary of an object (ITK's
/// `SignedMaurerDistanceMapImageFilter`).
///
/// The object is every pixel that differs from
/// [`DistanceMapOptions::background_value`]. Its boundary is the object pixels
/// that touch the background by a face, edge, or corner; they are at distance
/// zero, as in ITK, so the zero level lies half a pixel inside the object's
/// edge. The distances are exact.
///
/// If there is no boundary, because the image is all object or all background,
/// every pixel is `f32::MAX` (its square root unless
/// [`DistanceMapOptions::squared_distance`]) with the sign of its side, as in
/// ITK.
///
/// Unlike ITK, which ignores the direction matrix, this refuses an image whose
/// axes are not perpendicular unit vectors when spacing is used.
///
/// # Errors
///
/// As above.
pub fn signed_maurer_distance_map<T: Pixel>(
    image: &Image<T>,
    options: DistanceMapOptions,
) -> Result<Image<f32>> {
    let geometry = image.geometry();
    let spacing = distance_spacing(geometry, options.use_image_spacing)?;
    let background = T::from_f64(options.background_value);
    let floating = matches!(T::TYPE, PixelType::F32 | PixelType::F64);
    if !floating && background.to_f64() != options.background_value {
        return Err(Error::invalid(format!(
            "background value {} is not a {} value",
            options.background_value,
            T::TYPE
        )));
    }
    let object: Vec<bool> = image.data().iter().map(|&v| v != background).collect();
    let boundary = contour(geometry, &object);
    let nearest = nearest_sites(geometry, spacing, |o| boundary[o]);
    let mut out = Image::filled(geometry.clone(), 0.0f32)?;
    for ((o, n), &inside) in out.data_mut().iter_mut().zip(&nearest).zip(&object) {
        let squared = n.squared.min(f64::from(f32::MAX));
        let value = if options.squared_distance {
            squared
        } else {
            squared.sqrt()
        } as f32;
        *o = if inside == options.inside_is_positive {
            value
        } else {
            -value
        };
    }
    Ok(out)
}

/// The three outputs of [`danielsson_distance_map`].
#[derive(Clone, Debug)]
pub struct DanielssonDistanceMap<T: Pixel> {
    /// The distance to the nearest non-zero pixel.
    pub distance: Image<f32>,
    /// The value of that pixel (ITK's `VoronoiMap`).
    pub voronoi: Image<T>,
    /// The offset in pixels to that pixel, one image per axis (ITK's
    /// `VectorDistanceMap`, as separate scalar images).
    pub offsets: Vec<Image<i32>>,
}

/// The distance from every pixel to the nearest non-zero pixel (ITK's
/// `DanielssonDistanceMapImageFilter`).
///
/// The distances here are exact. ITK uses Danielsson's propagation, which can
/// overestimate a distance, by most of a pixel in sparse 3D images. Where two
/// pixels are equally near, the one that supplies the Voronoi value and offset
/// can differ from ITK's. The Voronoi map always holds input values (ITK with
/// `InputIsBinary` off).
///
/// # Errors
///
/// If there is no non-zero pixel (ITK returns a huge distance), an axis is
/// longer than `i32::MAX`, or, when spacing is used, the axes are not
/// perpendicular unit vectors.
pub fn danielsson_distance_map<T: Pixel>(
    image: &Image<T>,
    options: DistanceMapOptions,
) -> Result<DanielssonDistanceMap<T>> {
    let geometry = image.geometry();
    let spacing = distance_spacing(geometry, options.use_image_spacing)?;
    if geometry.size().iter().any(|&n| n > i32::MAX as usize) {
        return Err(Error::unsupported("an axis is too long for i32 offsets"));
    }
    let nearest = nearest_sites(geometry, spacing, |o| image.data()[o] != T::default());
    if nearest.iter().any(|n| n.site == NONE) {
        return Err(Error::invalid("the image has no non-zero pixel"));
    }
    let mut distance = Image::filled(geometry.clone(), 0.0f32)?;
    for (o, n) in distance.data_mut().iter_mut().zip(&nearest) {
        *o = if options.squared_distance {
            n.squared
        } else {
            n.squared.sqrt()
        } as f32;
    }
    let mut voronoi = Image::filled(geometry.clone(), T::default())?;
    for (o, n) in voronoi.data_mut().iter_mut().zip(&nearest) {
        *o = image.data()[n.site];
    }
    let mut offsets = Vec::new();
    for axis in 0..geometry.ndim() {
        let mut out = Image::filled(geometry.clone(), 0i32)?;
        for (p, (o, n)) in out.data_mut().iter_mut().zip(&nearest).enumerate() {
            *o =
                (geometry.index_of(n.site)[axis] as i64 - geometry.index_of(p)[axis] as i64) as i32;
        }
        offsets.push(out);
    }
    Ok(DanielssonDistanceMap {
        distance,
        voronoi,
        offsets,
    })
}

/// The signed distance of a binary image by two unsigned maps (ITK's
/// `SignedDanielssonDistanceMapImageFilter`): the distance to the object,
/// minus the distance to the background grown by one pixel. The object is
/// every non-zero pixel; [`DistanceMapOptions::background_value`] is not used.
///
/// The background grows into face and edge neighbours, not corner neighbours
/// of a voxel, as ITK's ball of radius one does. The distances are exact where
/// ITK's can be overestimates (see [`danielsson_distance_map`]).
///
/// # Errors
///
/// If the image is all zero or has no zero pixel, or, when spacing is used,
/// the axes are not perpendicular unit vectors.
pub fn signed_danielsson_distance_map<T: Pixel>(
    image: &Image<T>,
    options: DistanceMapOptions,
) -> Result<Image<f32>> {
    let geometry = image.geometry();
    let spacing = distance_spacing(geometry, options.use_image_spacing)?;
    let object: Vec<bool> = image.data().iter().map(|&v| v != T::default()).collect();
    if object.iter().all(|&v| v) || !object.iter().any(|&v| v) {
        return Err(Error::invalid(
            "the image needs both zero and non-zero pixels",
        ));
    }
    let outside = nearest_sites(geometry, spacing, |o| object[o]);
    let steps = neighborhood(geometry.ndim(), 2);
    let size = geometry.size4();
    let strides = geometry.strides();
    let inside = nearest_sites(geometry, spacing, |o| {
        let index = geometry.index_of(o);
        !object[o]
            || steps
                .iter()
                .any(|step| step_from(&index, step, &size, &strides).is_some_and(|q| !object[q]))
    });
    let mut out = Image::filled(geometry.clone(), 0.0f32)?;
    for ((o, a), b) in out.data_mut().iter_mut().zip(&outside).zip(&inside) {
        let value = if options.squared_distance {
            a.squared - b.squared
        } else {
            a.squared.sqrt() - b.squared.sqrt()
        } as f32;
        *o = if options.inside_is_positive {
            -value
        } else {
            value
        };
    }
    Ok(out)
}
