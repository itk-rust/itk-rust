//! Edge-preserving smoothing by solving partial differential equations:
//! anisotropic diffusion (P. Perona and J. Malik, 1990), modified curvature
//! diffusion (R. Whitaker and X. Xue, 2001), curvature flow, and min/max
//! curvature flow (R. Malladi and J. Sethian, 1996).
//!
//! All take explicit steps in single precision, as ITK does for `float` images.

use itk_core::{Error, Image, MAX_DIM, Pixel, Result};

use crate::smooth::{Grid, box_offsets, tabulate, to_f64};

/// The parameters of the anisotropic diffusion filters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnisotropicDiffusion {
    /// The number of time steps.
    pub iterations: usize,
    /// The length of a step. It is stable up to the smallest spacing divided by
    /// `2^(dimension + 1)`; larger steps are accepted, as by ITK.
    pub time_step: f64,
    /// How strong an edge must be to stop diffusion, relative to the average
    /// gradient magnitude: smaller keeps more edges.
    pub conductance: f64,
    /// How many steps pass between measurements of that average.
    pub conductance_update_interval: usize,
    /// Whether derivatives are per millimetre (else per pixel).
    pub use_image_spacing: bool,
}

impl Default for AnisotropicDiffusion {
    /// Five steps of 0.0625 with conductance 1, as ITK would take in 3D.
    fn default() -> Self {
        Self {
            iterations: 5,
            time_step: 0.0625,
            conductance: 1.0,
            conductance_update_interval: 1,
            use_image_spacing: true,
        }
    }
}

impl AnisotropicDiffusion {
    /// Refuses parameters that cannot be used.
    pub(crate) fn check(&self) -> Result<()> {
        check_steps(self.iterations, self.time_step)?;
        if !self.conductance.is_finite() {
            return Err(Error::invalid("conductance must be finite"));
        }
        if self.conductance_update_interval == 0 {
            return Err(Error::invalid(
                "conductance update interval must be positive",
            ));
        }
        Ok(())
    }
}

/// One over the spacing, or one.
fn scales<T: Pixel>(image: &Image<T>, use_image_spacing: bool) -> [f64; MAX_DIM] {
    let mut out = [1.0; MAX_DIM];
    if use_image_spacing {
        for (o, s) in out.iter_mut().zip(image.geometry().spacing()) {
            *o = s.recip();
        }
    }
    out
}

fn check_steps(iterations: usize, time_step: f64) -> Result<()> {
    if iterations > 1_000_000 {
        return Err(Error::invalid("more than a million iterations"));
    }
    if time_step > 0.0 && time_step.is_finite() {
        Ok(())
    } else {
        Err(Error::invalid("time step must be positive and finite"))
    }
}

fn single(data: &[f64]) -> Vec<f64> {
    data.iter().map(|&v| f64::from(v as f32)).collect()
}

fn finish<T: Pixel>(image: &Image<T>, data: &[f64]) -> Result<Image<f32>> {
    Image::new(
        image.geometry().clone(),
        data.iter().map(|&v| v as f32).collect(),
    )
}

/// The derivatives around one pixel that the diffusion terms are made of.
pub(crate) struct Differences {
    /// To the next pixel, along each axis.
    pub forward: [f64; MAX_DIM],
    /// From the previous pixel.
    pub back: [f64; MAX_DIM],
    /// For the face towards the next pixel, the squared gradient across it.
    pub ahead: [f64; MAX_DIM],
    /// The same for the face towards the previous pixel.
    pub behind: [f64; MAX_DIM],
}

pub(crate) fn differences(
    u: &[f64],
    grid: &Grid,
    scale: &[f64; MAX_DIM],
    offset: usize,
) -> Differences {
    let (next, previous) = grid.steps(offset);
    // The central difference along `a` at a pixel with the same steps.
    let central = |at: usize, a: usize| 0.5 * (u[at + next[a]] - u[at - previous[a]]) * scale[a];
    let mut out = Differences {
        forward: [0.0; MAX_DIM],
        back: [0.0; MAX_DIM],
        ahead: [0.0; MAX_DIM],
        behind: [0.0; MAX_DIM],
    };
    for i in 0..grid.ndim {
        let (up, down) = (offset + next[i], offset - previous[i]);
        out.forward[i] = (u[up] - u[offset]) * scale[i];
        out.back[i] = (u[offset] - u[down]) * scale[i];
        for j in (0..grid.ndim).filter(|&j| j != i) {
            // `next` and `previous` along `j` do not depend on the position along `i`.
            let here = central(offset, j);
            out.ahead[i] += 0.25 * (here + central(up, j)).powi(2);
            out.behind[i] += 0.25 * (here + central(down, j)).powi(2);
        }
    }
    out
}

/// Runs a diffusion whose update at a pixel is a function of its differences and
/// of `k = -2 * conductance^2 * average squared gradient magnitude`.
fn diffuse<T: Pixel>(
    image: &Image<T>,
    options: &AnisotropicDiffusion,
    update: impl Fn(&Differences, f64, usize) -> f64 + Sync,
) -> Result<Image<f32>> {
    options.check()?;
    let grid = Grid::new(image.geometry());
    let scale = scales(image, options.use_image_spacing);
    let mut u = single(&to_f64(image));
    let mut k = 0.0;
    for iteration in 0..options.iterations {
        if iteration % options.conductance_update_interval == 0 {
            let squared = tabulate(u.len(), |offset| {
                let (next, previous) = grid.steps(offset);
                (0..grid.ndim)
                    .map(|a| {
                        (0.5 * (u[offset + next[a]] - u[offset - previous[a]]) * scale[a]).powi(2)
                    })
                    .sum::<f64>()
            });
            let average = squared.iter().sum::<f64>() / squared.len() as f64;
            k = -2.0 * options.conductance * options.conductance * average;
        }
        u = tabulate(u.len(), |offset| {
            let d = differences(&u, &grid, &scale, offset);
            let value = u[offset] + options.time_step * update(&d, k, grid.ndim);
            f64::from(value as f32)
        });
    }
    finish(image, &u)
}

/// The weight of a flux, given the squared gradient magnitude at its face.
pub(crate) fn conductance(squared: f64, k: f64) -> f64 {
    if k == 0.0 { 0.0 } else { (squared / k).exp() }
}

/// Perona-Malik diffusion, as ITK's `GradientAnisotropicDiffusionImageFilter`.
///
/// # Errors
///
/// If a parameter is not usable.
pub fn gradient_anisotropic_diffusion<T: Pixel>(
    image: &Image<T>,
    options: &AnisotropicDiffusion,
) -> Result<Image<f32>> {
    diffuse(image, options, |d, k, ndim| {
        (0..ndim)
            .map(|i| {
                let (f, b) = (d.forward[i], d.back[i]);
                f * conductance(f * f + d.ahead[i], k) - b * conductance(b * b + d.behind[i], k)
            })
            .sum()
    })
}

/// Modified curvature diffusion, as ITK's
/// `CurvatureAnisotropicDiffusionImageFilter`.
///
/// # Errors
///
/// If a parameter is not usable.
pub fn curvature_anisotropic_diffusion<T: Pixel>(
    image: &Image<T>,
    options: &AnisotropicDiffusion,
) -> Result<Image<f32>> {
    diffuse(image, options, |d, k, ndim| {
        let mut speed = 0.0;
        for i in 0..ndim {
            let (f, b) = (d.forward[i], d.back[i]);
            let ahead = f * f + d.ahead[i];
            let behind = b * b + d.behind[i];
            speed += f / (1e-10 + ahead).sqrt() * conductance(ahead, k)
                - b / (1e-10 + behind).sqrt() * conductance(behind, k);
        }
        // Upwind differences for the gradient magnitude that carries the speed.
        let upwind: f64 = (0..ndim)
            .map(|i| {
                let (f, b) = (d.forward[i], d.back[i]);
                if speed > 0.0 {
                    b.min(0.0).powi(2) + f.max(0.0).powi(2)
                } else {
                    b.max(0.0).powi(2) + f.min(0.0).powi(2)
                }
            })
            .sum();
        upwind.sqrt() * speed
    })
}

/// The mean curvature times the gradient magnitude at a pixel, zero where the
/// image is flat.
fn curvature_speed(u: &[f64], grid: &Grid, scale: &[f64; MAX_DIM], offset: usize) -> f64 {
    let (next, previous) = grid.steps(offset);
    let mut first = [0.0; MAX_DIM];
    let mut second = [0.0; MAX_DIM];
    for a in 0..grid.ndim {
        let (up, down) = (u[offset + next[a]], u[offset - previous[a]]);
        first[a] = 0.5 * (up - down) * scale[a];
        second[a] = (up - 2.0 * u[offset] + down) * scale[a] * scale[a];
    }
    let squared: f64 = first.iter().map(|v| v * v).sum();
    if squared < 1e-9 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..grid.ndim {
        sum += second[i] * (squared - first[i] * first[i]);
        for j in i + 1..grid.ndim {
            let (up, down) = (offset + next[i], offset - previous[i]);
            let mixed = 0.25
                * (u[up + next[j]] - u[up - previous[j]] - u[down + next[j]]
                    + u[down - previous[j]])
                * scale[i]
                * scale[j];
            sum -= 2.0 * first[i] * first[j] * mixed;
        }
    }
    sum / squared
}

fn flow<T: Pixel>(
    image: &Image<T>,
    iterations: usize,
    time_step: f64,
    update: impl Fn(&[f64], &Grid, usize) -> f64 + Sync,
) -> Result<Image<f32>> {
    check_steps(iterations, time_step)?;
    let grid = Grid::new(image.geometry());
    let mut u = single(&to_f64(image));
    for _ in 0..iterations {
        u = tabulate(u.len(), |offset| {
            f64::from((u[offset] + time_step * update(&u, &grid, offset)) as f32)
        });
    }
    finish(image, &u)
}

/// Moves level sets with their curvature, as ITK's `CurvatureFlowImageFilter`.
/// ITK's default time step is 0.05.
///
/// # Errors
///
/// If there are more than a million iterations or the time step is not positive.
pub fn curvature_flow<T: Pixel>(
    image: &Image<T>,
    iterations: usize,
    time_step: f64,
    use_image_spacing: bool,
) -> Result<Image<f32>> {
    let scale = scales(image, use_image_spacing);
    flow(image, iterations, time_step, |u, grid, offset| {
        curvature_speed(u, grid, &scale, offset)
    })
}

/// The box offsets within `radius` of the centre: ITK's stencil for min/max flow.
fn ball(radius: usize, ndim: usize) -> Result<Vec<[isize; MAX_DIM]>> {
    if !(1..=16).contains(&radius) {
        return Err(Error::invalid("stencil radius must be from 1 to 16"));
    }
    let limit = (radius * radius) as isize;
    Ok(box_offsets(&[radius; MAX_DIM][..ndim])?
        .into_iter()
        .filter(|d| d.iter().map(|v| v * v).sum::<isize>() <= limit)
        .collect())
}

/// ITK's rounding of a position in the stencil, a half going up.
fn round_in_stencil(radius: f64, offset: f64) -> isize {
    (radius + offset + 0.5).floor() as isize - radius as isize
}

/// The value the min/max switch compares with: the mean of the pixels `radius`
/// away across the gradient.
fn level_across_gradient(
    u: &[f64],
    grid: &Grid,
    scale: &[f64; MAX_DIM],
    radius: usize,
    offset: usize,
) -> f64 {
    let (next, previous) = grid.steps(offset);
    let mut gradient = [0.0; MAX_DIM];
    for a in 0..grid.ndim {
        gradient[a] = 0.5 * (u[offset + next[a]] - u[offset - previous[a]]) * scale[a];
    }
    let length = gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
    if length == 0.0 {
        return 0.0;
    }
    let [x, y, z, _] = gradient.map(|g| g / length);
    let r = radius as f64;
    let round = |v: f64| round_in_stencil(r, v);
    let index = grid.index(offset);
    let mean = |points: &[[f64; 3]]| {
        let sum: f64 = points
            .iter()
            .map(|p| u[grid.clamped(&index, &[round(p[0]), round(p[1]), round(p[2]), 0])])
            .sum();
        sum / points.len() as f64
    };
    if grid.ndim == 2 {
        mean(&[[-r * y, r * x, 0.0], [r * y, -r * x, 0.0]])
    } else {
        // ITK takes the polar angle from `radius * z`, not `z`, and the azimuth
        // from `atan`, not `atan2`.
        let (sin_t, cos_t) = (r * z).clamp(-1.0, 1.0).acos().sin_cos();
        let phi = if x == 0.0 {
            std::f64::consts::FRAC_PI_2
        } else {
            (y / x).atan()
        };
        let (sin_p, cos_p) = phi.sin_cos();
        let (c, s) = (r * cos_t, r * sin_t);
        mean(&[
            [c * cos_p, c * sin_p, -s],
            [-c * cos_p, -c * sin_p, s],
            [-r * sin_p, r * cos_p, 0.0],
            [r * sin_p, -r * cos_p, 0.0],
        ])
    }
}

/// Curvature flow whose speed is cut to one sign by the mean of the ball around
/// the pixel: `switch` gets that mean, the speed, and the offset.
fn switched_flow<T: Pixel>(
    image: &Image<T>,
    iterations: usize,
    time_step: f64,
    radius: usize,
    switch: impl Fn(&[f64], &Grid, f64, f64, usize) -> f64 + Sync,
) -> Result<Image<f32>> {
    let ndim = image.geometry().ndim();
    let stencil = ball(radius, ndim)?;
    // As ITK, which divides the derivative scales by the stencil radius.
    let scale = scales(image, true).map(|s| s / radius as f64);
    flow(image, iterations, time_step, |u, grid, offset| {
        let speed = curvature_speed(u, grid, &scale, offset);
        if speed == 0.0 {
            return 0.0;
        }
        let index = grid.index(offset);
        let mean = stencil
            .iter()
            .map(|delta| u[grid.clamped(&index, delta)])
            .sum::<f64>()
            / stencil.len() as f64;
        switch(u, grid, mean, speed, offset)
    })
}

/// Min/max curvature flow, as ITK's `MinMaxCurvatureFlowImageFilter`, for 2D
/// and 3D images: noise smaller than the stencil is removed while larger
/// structures stay. ITK's default stencil radius is 2 pixels.
///
/// As in ITK, the curvature is computed from derivatives divided by the spacing
/// and also by the stencil radius, so a step of a given length moves less with a
/// larger radius.
///
/// # Errors
///
/// If the image is not 2D or 3D, the radius is not from 1 to 16, or as
/// [`curvature_flow`].
pub fn min_max_curvature_flow<T: Pixel>(
    image: &Image<T>,
    iterations: usize,
    time_step: f64,
    stencil_radius: usize,
) -> Result<Image<f32>> {
    if !(2..=3).contains(&image.geometry().ndim()) {
        return Err(Error::unsupported(
            "min/max curvature flow is for 2D and 3D",
        ));
    }
    let scale = scales(image, true);
    switched_flow(
        image,
        iterations,
        time_step,
        stencil_radius,
        |u, grid, mean, speed, offset| {
            if mean < level_across_gradient(u, grid, &scale, stencil_radius, offset) {
                speed.max(0.0)
            } else {
                speed.min(0.0)
            }
        },
    )
}

/// [`min_max_curvature_flow`] for two-valued images, as ITK's
/// `BinaryMinMaxCurvatureFlowImageFilter`: the mean of the ball is compared with
/// `threshold`, and below it only a falling step is taken.
///
/// # Errors
///
/// If the radius is not from 1 to 16, the threshold is not a number, or as
/// [`curvature_flow`].
pub fn binary_min_max_curvature_flow<T: Pixel>(
    image: &Image<T>,
    iterations: usize,
    time_step: f64,
    stencil_radius: usize,
    threshold: f64,
) -> Result<Image<f32>> {
    if threshold.is_nan() {
        return Err(Error::invalid("threshold is not a number"));
    }
    switched_flow(
        image,
        iterations,
        time_step,
        stencil_radius,
        |_, _, mean, speed, _| {
            if mean < threshold {
                speed.min(0.0)
            } else {
                speed.max(0.0)
            }
        },
    )
}
