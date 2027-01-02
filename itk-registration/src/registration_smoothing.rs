//! The recursive Gaussian smoother ITK's registration filters use, on `f64`
//! buffers.

use itk_core::{Error, Geometry, Result};

/// Deriche's fourth-order recursive approximation of a Gaussian (order 0) or
/// its first derivative (order 1) along one line, as ITK's
/// `RecursiveGaussianImageFilter`. Past an end, the edge value continues.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Recursive {
    n: [f64; 4],
    d: [f64; 4],
    m: [f64; 4],
}

impl Recursive {
    /// `sigma` in pixels.
    pub fn new(sigma: f64, derivative: bool) -> Self {
        // Deriche's fitted constants, as tabulated by Farneback and Westin.
        let (a1, b1, a2, b2) = if derivative {
            (-0.6724, -3.4327, 0.6724, 0.6100)
        } else {
            (1.3530, 1.8151, -0.3531, 0.0902)
        };
        let (w1, l1, w2, l2) = (0.6681, -1.3932, 2.0787, -1.3732);
        let (s1, c1) = f64::sin_cos(w1 / sigma);
        let (s2, c2) = f64::sin_cos(w2 / sigma);
        let (e1, e2) = (f64::exp(l1 / sigma), f64::exp(l2 / sigma));

        let mut n = [
            a1 + a2,
            e2 * (b2 * s2 - (a2 + 2.0 * a1) * c2) + e1 * (b1 * s1 - (a1 + 2.0 * a2) * c1),
            2.0 * e1 * e2 * ((a1 + a2) * c2 * c1 - b1 * c2 * s1 - b2 * c1 * s2)
                + a2 * e1 * e1
                + a1 * e2 * e2,
            e2 * e1 * e1 * (b2 * s2 - a2 * c2) + e1 * e2 * e2 * (b1 * s1 - a1 * c1),
        ];
        let d = [
            -2.0 * (e2 * c2 + e1 * c1),
            4.0 * c2 * c1 * e1 * e2 + e1 * e1 + e2 * e2,
            -2.0 * c1 * e1 * e2 * e2 - 2.0 * c2 * e2 * e1 * e1,
            e1 * e1 * e2 * e2,
        ];
        let sn: f64 = n.iter().sum();
        let sd = 1.0 + d.iter().sum::<f64>();
        let scale = if derivative {
            let dn = n[1] + 2.0 * n[2] + 3.0 * n[3];
            let dd = d[0] + 2.0 * d[1] + 3.0 * d[2] + 4.0 * d[3];
            2.0 * (sn * dd - dn * sd) / (sd * sd)
        } else {
            2.0 * sn / sd - n[0]
        };
        for v in &mut n {
            *v /= scale;
        }
        let sign = if derivative { -1.0 } else { 1.0 };
        let m = [
            sign * (n[1] - d[0] * n[0]),
            sign * (n[2] - d[1] * n[0]),
            sign * (n[3] - d[2] * n[0]),
            sign * (-d[3] * n[0]),
        ];
        Self { n, d, m }
    }

    /// Filters `line` into `out`.
    fn apply(&self, line: &[f64], out: &mut [f64], scratch: &mut [f64]) {
        let len = line.len();
        let sd = 1.0 + self.d.iter().sum::<f64>();
        let (n, d, m) = (&self.n, &self.d, &self.m);

        let edge = line[0];
        let steady = edge * n.iter().sum::<f64>() / sd;
        for i in 0..len {
            let x = |k: usize| if i >= k { line[i - k] } else { edge };
            let mut v: f64 = (0..4).map(|k| n[k] * x(k)).sum();
            for k in 1..=4 {
                v -= d[k - 1] * if i >= k { out[i - k] } else { steady };
            }
            out[i] = v;
        }

        let edge = line[len - 1];
        let steady = edge * m.iter().sum::<f64>() / sd;
        for i in (0..len).rev() {
            let x = |k: usize| if i + k < len { line[i + k] } else { edge };
            let mut v: f64 = (1..=4).map(|k| m[k - 1] * x(k)).sum();
            for k in 1..=4 {
                v -= d[k - 1] * if i + k < len { scratch[i + k] } else { steady };
            }
            scratch[i] = v;
        }
        for (o, s) in out.iter_mut().zip(scratch) {
            *o += *s;
        }
    }
}

/// Calls `f` on every line of `data` along `axis` and stores what it writes.
pub(crate) fn each_line(
    data: &mut [f64],
    geometry: &Geometry,
    axis: usize,
    mut f: impl FnMut(&[f64], &mut [f64]),
) {
    let n = geometry.size4()[axis];
    let stride = geometry.strides()[axis];
    let mut line = vec![0.0; n];
    let mut out = vec![0.0; n];
    for block in (0..data.len()).step_by(stride * n) {
        for start in block..block + stride {
            for (k, v) in line.iter_mut().enumerate() {
                *v = data[start + k * stride];
            }
            f(&line, &mut out);
            for (k, v) in out.iter().enumerate() {
                data[start + k * stride] = *v;
            }
        }
    }
}

/// Recursive Gaussian smoothing or differentiation along one axis, `sigma` in
/// millimetres. The derivative is per millimetre along the axis.
pub(crate) fn recursive_axis(
    data: &mut [f64],
    geometry: &Geometry,
    axis: usize,
    sigma: f64,
    derivative: bool,
) -> Result<()> {
    if geometry.size()[axis] < 4 {
        return Err(Error::invalid(
            "recursive Gaussian filtering needs four pixels along every axis",
        ));
    }
    let spacing = geometry.spacing()[axis];
    let filter = Recursive::new(sigma / spacing, derivative);
    let mut scratch = vec![0.0; geometry.size()[axis]];
    each_line(data, geometry, axis, |line, out| {
        filter.apply(line, out, &mut scratch);
        if derivative {
            for v in out {
                *v /= spacing;
            }
        }
    });
    Ok(())
}

/// ITK's `SmoothingRecursiveGaussianImageFilter`, `sigma` in millimetres.
/// With `single` every pass is held in single precision, as ITK does for all
/// but double images.
pub(crate) fn recursive_gaussian(
    data: &mut [f64],
    geometry: &Geometry,
    sigma: f64,
    single: bool,
) -> Result<()> {
    if !(sigma > 0.0 && sigma.is_finite()) {
        return Err(Error::invalid("sigma must be positive"));
    }
    // ITK runs the last axis first.
    let last = geometry.ndim() - 1;
    for axis in std::iter::once(last).chain(0..last) {
        recursive_axis(data, geometry, axis, sigma, false)?;
        if single {
            for v in data.iter_mut() {
                *v = f64::from(*v as f32);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_constant_passes_through_and_a_ramp_has_unit_slope() {
        let g = Geometry::new(&[64]).unwrap();
        let mut data = vec![7.0; 64];
        recursive_gaussian(&mut data, &g, 3.0, false).unwrap();
        assert!(data.iter().all(|v| (v - 7.0).abs() < 1e-9));
        let mut ramp: Vec<f64> = (0..64).map(f64::from).collect();
        recursive_axis(&mut ramp, &g, 0, 2.0, true).unwrap();
        assert!((ramp[32] - 1.0).abs() < 1e-3, "{}", ramp[32]);
    }
}
