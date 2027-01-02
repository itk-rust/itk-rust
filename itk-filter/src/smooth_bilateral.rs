//! Bilateral filtering, after C. Tomasi and R. Manduchi, "Bilateral filtering
//! for gray and color images" (1998).

use itk_core::{Error, Image, MAX_DIM, Pixel, Result};

use crate::smooth::{Grid, box_offsets, per_axis, tabulate, to_f64};

/// The entries of the table of range weights, ITK's default.
const SAMPLES: usize = 100;

/// Smooths while keeping edges, as ITK's `BilateralImageFilter`: each pixel
/// becomes the mean of its neighbours, weighted by a Gaussian of their distance
/// (`domain_sigma`, millimetres, one value or one per axis) and a Gaussian of
/// their difference in value (`range_sigma`). ITK's defaults are 4 and 50.
///
/// As in ITK the neighbourhood reaches 2.5 domain sigmas, values further than
/// four range sigmas are left out, and the range Gaussian is read from a table
/// of 100 steps. The result is `f32`; ITK by default returns the input type.
///
/// # Errors
///
/// If a sigma is not positive and finite, or the neighbourhood is larger than
/// about a million pixels.
pub fn bilateral<T: Pixel>(
    image: &Image<T>,
    domain_sigma: &[f64],
    range_sigma: f64,
) -> Result<Image<f32>> {
    let geometry = image.geometry();
    let ndim = geometry.ndim();
    let sigma = per_axis(domain_sigma, ndim, "domain sigma")?;
    let positive = |s: f64| s > 0.0 && s.is_finite();
    if !(sigma[..ndim].iter().all(|&s| positive(s)) && positive(range_sigma)) {
        return Err(Error::invalid("sigma must be positive and finite"));
    }
    let mut radius = [0; MAX_DIM];
    for (a, r) in radius.iter_mut().enumerate().take(ndim) {
        *r = (2.5 * sigma[a] / geometry.spacing()[a]).ceil() as usize;
    }
    let offsets = box_offsets(&radius[..ndim])?;
    let domain: Vec<f64> = offsets
        .iter()
        .map(|delta| {
            let squared: f64 = (0..ndim)
                .map(|a| (delta[a] as f64 * geometry.spacing()[a] / sigma[a]).powi(2))
                .sum();
            (-0.5 * squared).exp()
        })
        .collect();
    let reach = 4.0 * range_sigma;
    let range: Vec<f64> = (0..SAMPLES)
        .map(|i| {
            let difference = i as f64 * reach / SAMPLES as f64;
            (-0.5 * (difference / range_sigma).powi(2)).exp()
        })
        .collect();
    let per_step = SAMPLES as f64 / reach;
    let grid = Grid::new(geometry);
    let data = to_f64(image);
    let out = tabulate(geometry.len(), |offset| {
        let index = grid.index(offset);
        let centre = data[offset];
        let (mut sum, mut weights) = (0.0, 0.0);
        for (delta, near) in offsets.iter().zip(&domain) {
            let v = data[grid.clamped(&index, delta)];
            let difference = (v - centre).abs();
            if difference < reach {
                let w = near * range[((difference * per_step) as usize).min(SAMPLES - 1)];
                sum += w * v;
                weights += w;
            }
        }
        (sum / weights) as f32
    });
    Image::new(geometry.clone(), out)
}
