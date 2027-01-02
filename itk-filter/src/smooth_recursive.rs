//! Recursive (IIR) Gaussian filtering and its derivatives, after R. Deriche,
//! "Recursively implementing the Gaussian and its derivatives" (1993), with the
//! constants and normalisation of G. Farnebäck and C.-F. Westin, "Improving
//! Deriche-style recursive Gaussian filters" (2006).

use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, Result};

use crate::smooth::{filter_lines, per_axis, tabulate, to_f32, to_f64};

/// Which derivative of the Gaussian to filter with, as ITK's
/// `GaussianOrderEnum`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GaussianOrder {
    /// Smoothing.
    #[default]
    Zero,
    /// The first derivative.
    First,
    /// The second derivative.
    Second,
}

/// A fourth-order causal filter and its anticausal partner.
struct Deriche {
    n: [f64; 4],
    m: [f64; 4],
    d: [f64; 4],
}

/// The amplitudes of the two damped cosines, for each order.
const A1: [f64; 3] = [1.3530, -0.6724, -1.3563];
const B1: [f64; 3] = [1.8151, -3.4327, 5.2318];
const A2: [f64; 3] = [-0.3531, 0.6724, 0.3446];
const B2: [f64; 3] = [0.0902, 0.6100, -2.2355];
/// Their frequencies and decay rates.
const W1: f64 = 0.6681;
const L1: f64 = -1.3932;
const W2: f64 = 2.0787;
const L2: f64 = -1.3732;

impl Deriche {
    /// `sd` is the standard deviation in pixels.
    fn new(sd: f64, order: GaussianOrder) -> Result<Self> {
        let (s1, c1) = (W1 / sd).sin_cos();
        let (s2, c2) = (W2 / sd).sin_cos();
        let e1 = (L1 / sd).exp();
        let e2 = (L2 / sd).exp();
        let numerator = |k: usize| {
            let (a1, b1, a2, b2) = (A1[k], B1[k], A2[k], B2[k]);
            [
                a1 + a2,
                e2 * (b2 * s2 - (a2 + 2.0 * a1) * c2) + e1 * (b1 * s1 - (a1 + 2.0 * a2) * c1),
                2.0 * e1 * e2 * ((a1 + a2) * c2 * c1 - b1 * c2 * s1 - b2 * c1 * s2)
                    + a2 * e1 * e1
                    + a1 * e2 * e2,
                e2 * e1 * e1 * (b2 * s2 - a2 * c2) + e1 * e2 * e2 * (b1 * s1 - a1 * c1),
            ]
        };
        let d = [
            -2.0 * (e2 * c2 + e1 * c1),
            4.0 * c2 * c1 * e1 * e2 + e1 * e1 + e2 * e2,
            -2.0 * c1 * e1 * e2 * e2 - 2.0 * c2 * e2 * e1 * e1,
            e1 * e1 * e2 * e2,
        ];
        // The sum and first two moments of a coefficient list starting at `from`.
        let moments = |v: &[f64; 4], from: f64| {
            v.iter().enumerate().fold((0.0, 0.0, 0.0), |m, (i, &v)| {
                let i = i as f64 + from;
                (m.0 + v, m.1 + i * v, m.2 + i * i * v)
            })
        };
        let (mut sd_, dd, ed) = moments(&d, 1.0);
        sd_ += 1.0;
        let (n, alpha) = match order {
            GaussianOrder::Zero => {
                let n = numerator(0);
                let sn: f64 = n.iter().sum();
                (n, 2.0 * sn / sd_ - n[0])
            }
            GaussianOrder::First => {
                let n = numerator(1);
                let (sn, dn, _) = moments(&n, 0.0);
                (n, 2.0 * (sn * dd - dn * sd_) / (sd_ * sd_))
            }
            GaussianOrder::Second => {
                let n0 = numerator(0);
                let n2 = numerator(2);
                let sum = |v: &[f64; 4]| v.iter().sum::<f64>();
                let beta = -(2.0 * sum(&n2) - sd_ * n2[0]) / (2.0 * sum(&n0) - sd_ * n0[0]);
                let mut n = n2;
                for (a, b) in n.iter_mut().zip(n0) {
                    *a += beta * b;
                }
                let (sn, dn, en) = moments(&n, 0.0);
                let alpha = (en * sd_ * sd_ - ed * sn * sd_ - 2.0 * dn * dd * sd_
                    + 2.0 * dd * dd * sn)
                    / (sd_ * sd_ * sd_);
                (n, alpha)
            }
        };
        let n = n.map(|v| v / alpha);
        let sign = if order == GaussianOrder::First {
            -1.0
        } else {
            1.0
        };
        let m = [
            sign * (n[1] - d[0] * n[0]),
            sign * (n[2] - d[1] * n[0]),
            sign * (n[3] - d[2] * n[0]),
            sign * (-d[3] * n[0]),
        ];
        if !n.iter().chain(&m).chain(&d).all(|v| v.is_finite()) {
            return Err(Error::invalid("sigma is too small against the spacing"));
        }
        Ok(Self { n, m, d })
    }

    /// Filters one line, taking it to continue with its end values for ever.
    fn apply(&self, x: &[f64], out: &mut [f64]) {
        let (Some(&first), Some(&last)) = (x.first(), x.last()) else {
            return;
        };
        let dot =
            |a: &[f64; 4], b: &[f64; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
        let shift = |h: &mut [f64; 4], v: f64| *h = [v, h[0], h[1], h[2]];
        let gain = 1.0 + self.d.iter().sum::<f64>();
        // Forwards: inputs x[i], x[i-1], ... and outputs y[i-1], y[i-2], ...
        let mut xs = [first; 4];
        let mut ys = [first * self.n.iter().sum::<f64>() / gain; 4];
        for (o, &v) in out.iter_mut().zip(x) {
            shift(&mut xs, v);
            let y = dot(&self.n, &xs) - dot(&self.d, &ys);
            shift(&mut ys, y);
            *o = y;
        }
        // Backwards: inputs x[i+1], x[i+2], ...
        let mut xs = [last; 4];
        let mut ys = [last * self.m.iter().sum::<f64>() / gain; 4];
        for (o, &v) in out.iter_mut().zip(x).rev() {
            let y = dot(&self.m, &xs) - dot(&self.d, &ys);
            shift(&mut ys, y);
            shift(&mut xs, v);
            *o += y;
        }
    }
}

fn check_sigma(sigma: f64) -> Result<()> {
    if sigma > 0.0 && sigma.is_finite() {
        Ok(())
    } else {
        Err(Error::invalid("sigma must be positive and finite"))
    }
}

/// One pass along one axis, per pixel: a derivative is not divided by the
/// spacing.
fn pass(
    data: &mut [f64],
    geometry: &Geometry,
    axis: usize,
    sigma: f64,
    order: GaussianOrder,
) -> Result<()> {
    check_sigma(sigma)?;
    let sd = sigma / geometry.spacing()[axis];
    if sd > 1000.0 {
        return Err(Error::invalid("sigma exceeds 1000 pixels"));
    }
    if geometry.size4()[axis] < 4 {
        return Err(Error::invalid(format!(
            "recursive Gaussian filtering needs at least 4 pixels along axis {axis}"
        )));
    }
    let filter = Deriche::new(sd, order)?;
    filter_lines(data, geometry, axis, |x, out| filter.apply(x, out));
    Ok(())
}

/// The derivative of the smoothed image with the given order along each axis,
/// per millimetre.
fn derivative_of_gaussian(
    data: &[f64],
    geometry: &Geometry,
    sigma: f64,
    orders: [usize; MAX_DIM],
    normalize_across_scale: bool,
) -> Result<Vec<f64>> {
    let mut out = data.to_vec();
    let mut scale = 1.0;
    for (axis, &order) in orders.iter().enumerate().take(geometry.ndim()) {
        let kind = match order {
            0 => GaussianOrder::Zero,
            1 => GaussianOrder::First,
            _ => GaussianOrder::Second,
        };
        pass(&mut out, geometry, axis, sigma, kind)?;
        let per_pixel = geometry.spacing()[axis].recip();
        let across = if normalize_across_scale { sigma } else { 1.0 };
        scale *= (per_pixel * across).powi(order as i32);
    }
    for v in &mut out {
        *v *= scale;
    }
    Ok(out)
}

/// Smooths or differentiates along one axis with a recursive approximation to a
/// Gaussian of standard deviation `sigma` millimetres, as ITK's
/// `RecursiveGaussianImageFilter`.
///
/// As in ITK, a derivative is per pixel, not per millimetre, and
/// `normalize_across_scale` multiplies it by `sigma` to the power of the order.
/// The result is `f32` whatever the input type.
///
/// # Errors
///
/// If the axis does not exist or is shorter than 4 pixels, or `sigma` is not
/// positive, exceeds 1000 pixels, or is too small to compute.
pub fn recursive_gaussian<T: Pixel>(
    image: &Image<T>,
    axis: usize,
    sigma: f64,
    order: GaussianOrder,
    normalize_across_scale: bool,
) -> Result<Image<f32>> {
    let geometry = image.geometry();
    if axis >= geometry.ndim() {
        return Err(Error::invalid(format!("no axis {axis}")));
    }
    let mut data = to_f64(image);
    pass(&mut data, geometry, axis, sigma, order)?;
    if normalize_across_scale {
        let power = match order {
            GaussianOrder::Zero => 0,
            GaussianOrder::First => 1,
            GaussianOrder::Second => 2,
        };
        for v in &mut data {
            *v *= sigma.powi(power);
        }
    }
    to_f32(geometry, &data)
}

/// Gaussian smoothing by [`recursive_gaussian`] along every axis, as ITK's
/// `SmoothingRecursiveGaussianImageFilter`. `sigma` holds one value for all
/// axes or one for each, in millimetres.
///
/// The result is `f32`; ITK by default returns the input type, truncating.
///
/// # Errors
///
/// As [`recursive_gaussian`], for every axis, or if the number of sigmas is
/// wrong.
pub fn smoothing_recursive_gaussian<T: Pixel>(
    image: &Image<T>,
    sigma: &[f64],
) -> Result<Image<f32>> {
    let geometry = image.geometry();
    let ndim = geometry.ndim();
    let sigma = per_axis(sigma, ndim, "sigma")?;
    let mut data = to_f64(image);
    // The last axis first and single precision between passes, as ITK does.
    for axis in std::iter::once(ndim - 1).chain(0..ndim - 1) {
        pass(&mut data, geometry, axis, sigma[axis], GaussianOrder::Zero)?;
        for v in &mut data {
            *v = f64::from(*v as f32);
        }
    }
    to_f32(geometry, &data)
}

/// The derivative along each index axis, per millimetre along that axis.
fn index_derivatives(
    data: &[f64],
    geometry: &Geometry,
    sigma: f64,
    normalize_across_scale: bool,
) -> Result<Vec<Vec<f64>>> {
    (0..geometry.ndim())
        .map(|d| {
            let mut orders = [0; MAX_DIM];
            orders[d] = 1;
            derivative_of_gaussian(data, geometry, sigma, orders, normalize_across_scale)
        })
        .collect()
}

/// The gradient of the Gaussian-smoothed image per millimetre, in physical
/// (LPS) coordinates, one image per axis, as ITK's
/// `GradientRecursiveGaussianImageFilter` (whose output is one vector image).
///
/// `normalize_across_scale` multiplies the result by `sigma`. For a direction
/// matrix that is not orthonormal the components are transformed as a
/// covariant vector, where ITK multiplies by the direction matrix.
///
/// # Errors
///
/// As [`recursive_gaussian`], for every axis.
pub fn gradient_recursive_gaussian<T: Pixel>(
    image: &Image<T>,
    sigma: f64,
    normalize_across_scale: bool,
) -> Result<Vec<Image<f32>>> {
    let geometry = image.geometry();
    let parts = index_derivatives(&to_f64(image), geometry, sigma, normalize_across_scale)?;
    (0..geometry.ndim())
        .map(|component| {
            let data = tabulate(geometry.len(), |offset| {
                let mut gradient = [0.0; MAX_DIM];
                for (a, part) in parts.iter().enumerate() {
                    // Back to per pixel, as `index_gradient_to_physical` takes it.
                    gradient[a] = part[offset] * geometry.spacing()[a];
                }
                geometry.index_gradient_to_physical(&gradient)[component] as f32
            });
            Image::new(geometry.clone(), data)
        })
        .collect()
}

/// The length of the gradient of the Gaussian-smoothed image per millimetre, as
/// ITK's `GradientMagnitudeRecursiveGaussianImageFilter`.
///
/// # Errors
///
/// As [`recursive_gaussian`], for every axis.
pub fn gradient_magnitude_recursive_gaussian<T: Pixel>(
    image: &Image<T>,
    sigma: f64,
    normalize_across_scale: bool,
) -> Result<Image<f32>> {
    let geometry = image.geometry();
    let parts = index_derivatives(&to_f64(image), geometry, sigma, normalize_across_scale)?;
    let data = tabulate(geometry.len(), |offset| {
        parts
            .iter()
            .map(|p| p[offset] * p[offset])
            .sum::<f64>()
            .sqrt() as f32
    });
    Image::new(geometry.clone(), data)
}

/// The Laplacian of the Gaussian-smoothed image per square millimetre, as ITK's
/// `LaplacianRecursiveGaussianImageFilter`. `normalize_across_scale` multiplies
/// the result by `sigma` squared.
///
/// # Errors
///
/// As [`recursive_gaussian`], for every axis.
pub fn laplacian_recursive_gaussian<T: Pixel>(
    image: &Image<T>,
    sigma: f64,
    normalize_across_scale: bool,
) -> Result<Image<f32>> {
    let geometry = image.geometry();
    let data = to_f64(image);
    let mut total = vec![0.0; data.len()];
    for axis in 0..geometry.ndim() {
        let mut orders = [0; MAX_DIM];
        orders[axis] = 2;
        let second =
            derivative_of_gaussian(&data, geometry, sigma, orders, normalize_across_scale)?;
        for (t, s) in total.iter_mut().zip(second) {
            *t += s;
        }
    }
    to_f32(geometry, &total)
}

/// The second derivatives of the Gaussian-smoothed image per square millimetre,
/// as ITK's `HessianRecursiveGaussianImageFilter`.
///
/// ITK returns one symmetric tensor image; this returns its upper triangle row
/// by row, one image each: `xx, xy, yy` in 2D and `xx, xy, xz, yy, yz, zz` in
/// 3D. As in ITK 5.4 the derivatives are along the image axes, not rotated by
/// the direction matrix, which leaves eigenvalues unchanged.
/// `normalize_across_scale` multiplies the result by `sigma` squared.
///
/// # Errors
///
/// As [`recursive_gaussian`], for every axis.
pub fn hessian_recursive_gaussian<T: Pixel>(
    image: &Image<T>,
    sigma: f64,
    normalize_across_scale: bool,
) -> Result<Vec<Image<f32>>> {
    let geometry = image.geometry();
    let data = to_f64(image);
    let mut out = Vec::new();
    for i in 0..geometry.ndim() {
        for j in i..geometry.ndim() {
            let mut orders = [0; MAX_DIM];
            orders[i] += 1;
            orders[j] += 1;
            let part =
                derivative_of_gaussian(&data, geometry, sigma, orders, normalize_across_scale)?;
            out.push(to_f32(geometry, &part)?);
        }
    }
    Ok(out)
}
