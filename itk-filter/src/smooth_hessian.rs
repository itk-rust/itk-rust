//! Measures of tubes, plates, and blobs from the eigenvalues of the Hessian:
//! A. Frangi et al. (1998) as generalised by L. Antiga (2007), Y. Sato et al.
//! (1998), and their maximum over scales.

use itk_core::{Error, Image, MAX_DIM, Pixel, Result};

use crate::smooth::tabulate;
use crate::smooth_recursive::hessian_recursive_gaussian;

/// The eigenvalues of a symmetric matrix of order `n`, ascending, by Jacobi
/// rotations. Entries past `n` are zero.
pub(crate) fn eigenvalues(mut a: [[f64; MAX_DIM]; MAX_DIM], n: usize) -> [f64; MAX_DIM] {
    for _sweep in 0..50 {
        let off: f64 = (0..n)
            .flat_map(|p| (p + 1..n).map(move |q| (p, q)))
            .map(|(p, q)| a[p][q].abs())
            .sum();
        if off == 0.0 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p][q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for row in a.iter_mut().take(n) {
                    let (x, y) = (row[p], row[q]);
                    row[p] = c * x - s * y;
                    row[q] = s * x + c * y;
                }
                let (top, bottom) = a.split_at_mut(q);
                for (x, y) in top[p].iter_mut().zip(bottom[0].iter_mut()).take(n) {
                    let (u, v) = (*x, *y);
                    *x = c * u - s * v;
                    *y = s * u + c * v;
                }
                a[p][q] = 0.0;
                a[q][p] = 0.0;
            }
        }
    }
    let mut out = [0.0; MAX_DIM];
    for (i, o) in out.iter_mut().enumerate().take(n) {
        *o = a[i][i];
    }
    out[..n].sort_by(f64::total_cmp);
    out
}

/// Checks that the images are the upper triangle of a tensor, and returns its
/// order.
fn tensor_order(hessian: &[Image<f32>]) -> Result<usize> {
    let Some(first) = hessian.first() else {
        return Err(Error::invalid("a Hessian needs component images"));
    };
    let n = first.geometry().ndim();
    if hessian.len() != n * (n + 1) / 2 {
        return Err(Error::invalid(format!(
            "a {n}D Hessian has {} components, got {}",
            n * (n + 1) / 2,
            hessian.len()
        )));
    }
    if !hessian
        .iter()
        .all(|c| c.geometry().same_grid(first.geometry()))
    {
        return Err(Error::invalid(
            "the Hessian components are on different grids",
        ));
    }
    Ok(n)
}

/// Applies `measure` to the eigenvalues at every pixel.
fn per_eigenvalues(
    hessian: &[Image<f32>],
    n: usize,
    measure: impl Fn([f64; MAX_DIM]) -> f64 + Sync,
) -> Result<Image<f32>> {
    let geometry = hessian[0].geometry();
    let out = tabulate(geometry.len(), |offset| {
        let mut a = [[0.0; MAX_DIM]; MAX_DIM];
        let mut components = hessian.iter();
        for i in 0..n {
            for j in i..n {
                if let Some(c) = components.next() {
                    a[i][j] = f64::from(c.data()[offset]);
                    a[j][i] = a[i][j];
                }
            }
        }
        measure(eigenvalues(a, n)) as f32
    });
    Image::new(geometry.clone(), out)
}

/// The parameters of [`hessian_to_objectness_measure`]. The defaults are ITK's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Objectness {
    /// The weight against plate-like shapes (`R_A`).
    pub alpha: f64,
    /// The weight against blob-like shapes (`R_B`).
    pub beta: f64,
    /// The weight against faint structure (the Frobenius norm).
    pub gamma: f64,
    /// 0 for blobs, 1 for tubes, 2 for plates; less than the image dimension.
    pub object_dimension: usize,
    /// Whether the objects are brighter than their surroundings.
    pub bright_object: bool,
    /// Whether to multiply by the largest eigenvalue magnitude.
    pub scale_objectness_measure: bool,
}

impl Default for Objectness {
    fn default() -> Self {
        Self {
            alpha: 0.5,
            beta: 0.5,
            gamma: 5.0,
            object_dimension: 1,
            bright_object: true,
            scale_objectness_measure: true,
        }
    }
}

/// How much each pixel looks like an object of the chosen dimension, as ITK's
/// `HessianToObjectnessMeasureImageFilter`. `hessian` is what
/// [`hessian_recursive_gaussian`] returns.
///
/// # Errors
///
/// If the components do not make a Hessian, `alpha`, `beta`, or `gamma` is not
/// positive, or the object dimension is not less than the image dimension.
pub fn hessian_to_objectness_measure(
    hessian: &[Image<f32>],
    parameters: &Objectness,
) -> Result<Image<f32>> {
    let n = tensor_order(hessian)?;
    let p = *parameters;
    if !(p.alpha > 0.0 && p.beta > 0.0 && p.gamma > 0.0) {
        return Err(Error::invalid("alpha, beta, and gamma must be positive"));
    }
    let m = p.object_dimension;
    if m >= n {
        return Err(Error::invalid(format!(
            "object dimension {m} in a {n}D image"
        )));
    }
    let gauss = |ratio: f64, width: f64| (-0.5 * (ratio / width).powi(2)).exp();
    per_eigenvalues(hessian, n, move |mut values| {
        values[..n].sort_by(|a, b| a.abs().total_cmp(&b.abs()));
        let wrong_sign = |&v: &f64| if p.bright_object { v > 0.0 } else { v < 0.0 };
        if values[m..n].iter().any(wrong_sign) {
            return 0.0;
        }
        let size = values.map(f64::abs);
        // The ratio of one magnitude to the geometric mean of the larger ones.
        let ratio = |at: usize, from: usize| {
            let product: f64 = size[from..n].iter().product();
            if product > 0.0 {
                size[at] / product.powf(1.0 / (n - from) as f64)
            } else {
                0.0
            }
        };
        let mut measure = 1.0;
        if m + 1 < n {
            measure *= 1.0 - gauss(ratio(m, m + 1), p.alpha);
        }
        if m > 0 {
            measure *= gauss(ratio(m - 1, m), p.beta);
        }
        let norm = values[..n].iter().map(|v| v * v).sum::<f64>().sqrt();
        measure *= 1.0 - gauss(norm, p.gamma);
        if p.scale_objectness_measure {
            measure *= size[n - 1];
        }
        measure
    })
}

/// Sato's line filter for bright tubes, as ITK's
/// `Hessian3DToVesselnessMeasureImageFilter`. ITK's defaults are `alpha1` 0.5
/// and `alpha2` 2.
///
/// # Errors
///
/// If the Hessian is not 3D or an alpha is not positive.
pub fn hessian_3d_to_vesselness_measure(
    hessian: &[Image<f32>],
    alpha1: f64,
    alpha2: f64,
) -> Result<Image<f32>> {
    let n = tensor_order(hessian)?;
    if n != 3 {
        return Err(Error::unsupported("the vesselness measure is for 3D"));
    }
    if !(alpha1 > 0.0 && alpha2 > 0.0) {
        return Err(Error::invalid("alpha1 and alpha2 must be positive"));
    }
    per_eigenvalues(hessian, n, move |[first, middle, last, _]| {
        let strength = (-middle).min(-first);
        if strength > 0.0 {
            let alpha = if last <= 0.0 { alpha1 } else { alpha2 };
            strength * (-0.5 * (last / (alpha * strength)).powi(2)).exp()
        } else {
            0.0
        }
    })
}

/// How the scales between the smallest and largest are spaced, as ITK's
/// `SigmaStepMethodEnum`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SigmaStepMethod {
    /// By a constant difference.
    Equispaced,
    /// By a constant ratio.
    #[default]
    Logarithmic,
}

/// The scales [`multi_scale_hessian_based_measure`] looks at. The defaults are
/// ITK's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SigmaSteps {
    /// The smallest sigma, in millimetres.
    pub minimum: f64,
    /// The largest.
    pub maximum: f64,
    /// How many, at most 1000.
    pub steps: usize,
    /// How they are spaced.
    pub method: SigmaStepMethod,
}

impl Default for SigmaSteps {
    fn default() -> Self {
        Self {
            minimum: 0.2,
            maximum: 2.0,
            steps: 10,
            method: SigmaStepMethod::Logarithmic,
        }
    }
}

impl SigmaSteps {
    fn sigma(&self, step: usize) -> f64 {
        if self.steps < 2 {
            return self.minimum;
        }
        let last = (self.steps - 1) as f64;
        match self.method {
            SigmaStepMethod::Equispaced => {
                self.minimum + step as f64 * (self.maximum - self.minimum) / last
            }
            SigmaStepMethod::Logarithmic => {
                (self.minimum.ln() + step as f64 * (self.maximum / self.minimum).ln() / last).exp()
            }
        }
    }
}

/// The result of [`multi_scale_hessian_based_measure`].
#[derive(Clone, Debug)]
pub struct MultiScaleMeasure {
    /// The largest response over the scales.
    pub measure: Image<f32>,
    /// The sigma that gave it, and zero where no scale did.
    pub scales: Image<f32>,
}

/// The largest over several scales of a measure of the scale-normalised Hessian,
/// as ITK's `MultiScaleHessianBasedMeasureImageFilter`. `measure` is typically
/// [`hessian_to_objectness_measure`] or [`hessian_3d_to_vesselness_measure`].
///
/// With `non_negative` (ITK's default) the response starts at zero, so that
/// negative measures are not reported.
///
/// # Errors
///
/// If the sigmas are not positive and ordered, there are no or more than 1000
/// steps, or as [`hessian_recursive_gaussian`] and `measure`.
pub fn multi_scale_hessian_based_measure<T: Pixel>(
    image: &Image<T>,
    sigmas: &SigmaSteps,
    non_negative: bool,
    measure: impl Fn(&[Image<f32>]) -> Result<Image<f32>>,
) -> Result<MultiScaleMeasure> {
    if !(sigmas.minimum > 0.0 && sigmas.maximum >= sigmas.minimum && sigmas.maximum.is_finite()) {
        return Err(Error::invalid("sigmas must be positive and in order"));
    }
    if !(1..=1000).contains(&sigmas.steps) {
        return Err(Error::invalid(
            "the number of sigma steps must be 1 to 1000",
        ));
    }
    let geometry = image.geometry();
    let start = if non_negative { 0.0 } else { f32::MIN };
    let mut best = Image::filled(geometry.clone(), start)?;
    let mut scales = Image::filled(geometry.clone(), 0.0f32)?;
    for step in 0..sigmas.steps {
        let sigma = sigmas.sigma(step);
        let response = measure(&hessian_recursive_gaussian(image, sigma, true)?)?;
        if !response.geometry().same_grid(geometry) {
            return Err(Error::invalid("the measure changed the grid"));
        }
        for ((b, s), &r) in best
            .data_mut()
            .iter_mut()
            .zip(scales.data_mut())
            .zip(response.data())
        {
            if r > *b {
                *b = r;
                *s = sigma as f32;
            }
        }
    }
    Ok(MultiScaleMeasure {
        measure: best,
        scales,
    })
}

#[cfg(test)]
mod tests {
    use super::eigenvalues;

    #[test]
    fn jacobi_keeps_trace_norm_and_determinant() {
        let a = [
            [2.0, 1.0, -3.0, 0.0],
            [1.0, -4.0, 0.5, 0.0],
            [-3.0, 0.5, 1.0, 0.0],
            [0.0; 4],
        ];
        let v = eigenvalues(a, 3);
        assert!(v[0] <= v[1] && v[1] <= v[2]);
        assert!((v[..3].iter().sum::<f64>() - -1.0).abs() < 1e-12);
        let squares: f64 = v.iter().map(|x| x * x).sum();
        assert!((squares - (4.0 + 16.0 + 1.0 + 2.0 * (1.0 + 9.0 + 0.25))).abs() < 1e-12);
        let det = 2.0 * (-4.0 - 0.25) - (1.0 + 1.5) - 3.0 * (0.5 - 12.0);
        assert!((v[0] * v[1] * v[2] - det).abs() < 1e-12);
    }
}
