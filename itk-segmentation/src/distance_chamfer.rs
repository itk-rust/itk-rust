//! Approximate distance maps: chamfer propagation and iso-contour distances.

use itk_core::{Error, Image, MAX_DIM, Pixel, Result};

use crate::distance_lines::{neighborhood, step_from};

/// Borgefors' chamfer weights for a step along one, two, and three axes.
const WEIGHTS: [f64; 3] = [0.92644, 1.34065, 1.65849];

/// Spreads distances outwards from a narrow band by a forward and a backward
/// pass of a 3x3 chamfer (ITK's `FastChamferDistanceImageFilter`).
///
/// Values of zero or a little above spread upwards, values of zero or a little
/// below spread downwards, and values of magnitude `maximum_distance` or more
/// (ITK's default is 10) spread nothing. Steps are in pixels; spacing is not
/// used, as in ITK.
///
/// # Errors
///
/// If the image has four dimensions, or `maximum_distance` is not positive.
pub fn fast_chamfer_distance<T: Pixel>(
    image: &Image<T>,
    maximum_distance: f64,
) -> Result<Image<f32>> {
    let geometry = image.geometry();
    if geometry.ndim() > WEIGHTS.len() {
        return Err(Error::unsupported("chamfer distance of a 4D image"));
    }
    if maximum_distance.is_nan() || maximum_distance <= 0.0 {
        return Err(Error::invalid("maximum distance must be positive"));
    }
    let mut out: Image<f32> = image.cast();
    let size = geometry.size4();
    let strides = geometry.strides();
    // The neighbours that come later in the buffer.
    let forward: Vec<([isize; MAX_DIM], f64)> = neighborhood(geometry.ndim(), geometry.ndim())
        .into_iter()
        .filter(|s| s.iter().rev().find(|&&v| v != 0) == Some(&1))
        .map(|s| (s, WEIGHTS[s.iter().filter(|&&v| v != 0).count() - 1]))
        .collect();
    let data = out.data_mut();
    for sign in [1, -1] {
        let steps: Vec<([isize; MAX_DIM], f64)> = forward
            .iter()
            .map(|&(s, w)| (s.map(|v| v * sign), w))
            .collect();
        for k in 0..geometry.len() {
            let p = if sign > 0 { k } else { geometry.len() - 1 - k };
            let c = f64::from(data[p]);
            if c.is_nan() || c.abs() >= maximum_distance {
                continue;
            }
            let index = geometry.index_of(p);
            for (step, w) in &steps {
                let Some(q) = step_from(&index, step, &size, &strides) else {
                    continue;
                };
                if c >= -WEIGHTS[0] && c + w < f64::from(data[q]) {
                    data[q] = (c + w) as f32;
                }
                if c <= WEIGHTS[0] && c - w > f64::from(data[q]) {
                    data[q] = (c - w) as f32;
                }
            }
        }
    }
    Ok(out)
}

/// The signed distance to a level set in the pixels on either side of it
/// (ITK's `IsoContourDistanceImageFilter`).
///
/// Where two face neighbours lie on different sides of `level`, the crossing is
/// found by linear interpolation and its distance is projected onto the normal
/// estimated from central differences. Every other pixel is `far_value` (ITK's
/// default is 10) with the sign of its side, or zero if it is on the level.
/// Distances are in millimetres along the index axes.
///
/// # Errors
///
/// If the gradient vanishes at a crossing, as in ITK, or the axes are not
/// perpendicular unit vectors.
pub fn iso_contour_distance<T: Pixel>(
    image: &Image<T>,
    level: f64,
    far_value: f64,
) -> Result<Image<f32>> {
    let spacing = crate::distance_lines::distance_spacing(image.geometry(), true)?;
    iso_contour(image, level, far_value, spacing)
}

fn iso_contour<T: Pixel>(
    image: &Image<T>,
    level: f64,
    far_value: f64,
    spacing: [f64; MAX_DIM],
) -> Result<Image<f32>> {
    let geometry = image.geometry();
    let ndim = geometry.ndim();
    let size = geometry.size4();
    let strides = geometry.strides();
    let value = |o: usize| image.data()[o].to_f64() - level;
    let mut out = Image::from_fn(geometry.clone(), |i| {
        let o = (0..MAX_DIM).map(|a| i[a] * strides[a]).sum();
        let v = value(o);
        if v > 0.0 {
            far_value as f32
        } else if v < 0.0 {
            -far_value as f32
        } else {
            0.0
        }
    })?;
    // Central differences, repeating the edge pixel.
    let gradient = |o: usize, index: &[usize; MAX_DIM]| {
        let mut g = [0.0; MAX_DIM];
        for a in 0..ndim {
            let low = if index[a] > 0 { o - strides[a] } else { o };
            let high = if index[a] + 1 < size[a] {
                o + strides[a]
            } else {
                o
            };
            g[a] = (value(high) - value(low)) / (2.0 * spacing[a]);
        }
        g
    };
    for p in 0..geometry.len() {
        let index = geometry.index_of(p);
        let v0 = value(p);
        for a in (0..ndim).rev() {
            if index[a] + 1 >= size[a] {
                continue;
            }
            let q = p + strides[a];
            let v1 = value(q);
            if (v0 > 0.0) == (v1 > 0.0) {
                continue;
            }
            let mut next = index;
            next[a] += 1;
            let (g0, g1) = (gradient(p, &index), gradient(q, &next));
            let sum: [f64; MAX_DIM] = std::array::from_fn(|k| g0[k] + g1[k]);
            let norm = sum.iter().map(|g| g * g).sum::<f64>().sqrt();
            if norm.is_nan() || norm <= f64::from(f32::MIN_POSITIVE) {
                return Err(Error::invalid(
                    "the gradient vanishes where the level set crosses",
                ));
            }
            let scale = sum[a].abs() * spacing[a] / norm / (v0 - v1).abs();
            for (o, v) in [(p, v0), (q, v1)] {
                let d = v * scale;
                if d.abs() < f64::from(out.data()[o].abs()) {
                    out.data_mut()[o] = d as f32;
                }
            }
        }
    }
    Ok(out)
}

/// The signed distance map of a two-valued image (ITK's
/// `ApproximateSignedDistanceMapImageFilter`): [`iso_contour_distance`] of the
/// level halfway between the two values, spread by
/// [`fast_chamfer_distance`] out to the image diagonal. The side of
/// `inside_value` is negative.
///
/// The result is in pixels. ITK measures the pixels next to the boundary with
/// the image spacing and then adds steps in pixels; here both are in pixels, so
/// the two agree when the spacing is one.
///
/// # Errors
///
/// If the two values are equal or not finite, the image has four dimensions,
/// or the gradient vanishes at a crossing.
pub fn approximate_signed_distance_map<T: Pixel>(
    image: &Image<T>,
    inside_value: f64,
    outside_value: f64,
) -> Result<Image<f32>> {
    if !(inside_value.is_finite() && outside_value.is_finite()) || inside_value == outside_value {
        return Err(Error::invalid(
            "inside and outside values must be finite and differ",
        ));
    }
    let diagonal = image
        .geometry()
        .size()
        .iter()
        .map(|&s| (s as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    let level = (inside_value + outside_value) / 2.0;
    let band = iso_contour(image, level, diagonal + 1.0, [1.0; MAX_DIM])?;
    let mut out = fast_chamfer_distance(&band, diagonal)?;
    if inside_value > outside_value {
        for v in out.data_mut() {
            *v = -*v;
        }
    }
    Ok(out)
}
