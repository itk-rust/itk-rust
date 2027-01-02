//! Filters of vector images, each vector given as one scalar image per
//! component on a common grid.

use itk_core::{Error, Image, MAX_DIM, Pixel, Result};

use crate::smooth::{Grid, tabulate, to_f64};
use crate::smooth_diffusion::{AnisotropicDiffusion, Differences, conductance, differences};
use crate::smooth_hessian::eigenvalues;

/// The components as `f64`, having checked that there are some and that they
/// share a grid.
fn components_of<T: Pixel>(images: &[Image<T>]) -> Result<Vec<Vec<f64>>> {
    let Some(first) = images.first() else {
        return Err(Error::invalid("a vector image needs component images"));
    };
    if !images
        .iter()
        .all(|c| c.geometry().same_grid(first.geometry()))
    {
        return Err(Error::invalid("the components are on different grids"));
    }
    Ok(images.iter().map(to_f64).collect())
}

/// The gradient magnitude of a vector image, as ITK's
/// `VectorGradientMagnitudeImageFilter`, from central differences of every
/// component.
///
/// With `use_principal_components` (ITK's default) the result is what ITK 5.4
/// computes: the largest eigenvalue of `J^T J` less the next one, where `J` is
/// the Jacobian. Note that it is a squared quantity, not a length. Without it
/// the result is the Frobenius norm of the Jacobian.
///
/// # Errors
///
/// If there are no components or their grids differ.
pub fn vector_gradient_magnitude<T: Pixel>(
    images: &[Image<T>],
    use_principal_components: bool,
    use_image_spacing: bool,
) -> Result<Image<f32>> {
    let parts = components_of(images)?;
    let geometry = images[0].geometry();
    let grid = Grid::new(geometry);
    let mut scale = [1.0; MAX_DIM];
    if use_image_spacing {
        for (s, spacing) in scale.iter_mut().zip(geometry.spacing()) {
            *s = spacing.recip();
        }
    }
    let n = grid.ndim;
    let out = tabulate(geometry.len(), |offset| {
        let (next, previous) = grid.steps(offset);
        let mut product = [[0.0; MAX_DIM]; MAX_DIM];
        for u in &parts {
            let mut d = [0.0; MAX_DIM];
            for a in 0..n {
                d[a] = 0.5 * (u[offset + next[a]] - u[offset - previous[a]]) * scale[a];
            }
            for (row, x) in product.iter_mut().zip(d) {
                for (p, y) in row.iter_mut().zip(d) {
                    *p += x * y;
                }
            }
        }
        if use_principal_components {
            let values = eigenvalues(product, n);
            (values[n - 1] - if n > 1 { values[n - 2] } else { 0.0 }) as f32
        } else {
            (0..n).map(|a| product[a][a]).sum::<f64>().sqrt() as f32
        }
    });
    Image::new(geometry.clone(), out)
}

/// Perona-Malik diffusion of all components with one conductance, as ITK's
/// `VectorGradientAnisotropicDiffusionImageFilter`, so that an edge in any
/// component stops the diffusion of all.
///
/// As in ITK 5.4, and unlike [`crate::gradient_anisotropic_diffusion`], the
/// average gradient magnitude that `conductance` refers to is measured per
/// pixel even with `use_image_spacing`.
///
/// # Errors
///
/// If there are no components, their grids differ, or a parameter is not
/// usable.
pub fn vector_gradient_anisotropic_diffusion<T: Pixel>(
    images: &[Image<T>],
    options: &AnisotropicDiffusion,
) -> Result<Vec<Image<f32>>> {
    options.check()?;
    let mut parts = components_of(images)?;
    let geometry = images[0].geometry();
    let grid = Grid::new(geometry);
    let mut scale = [1.0; MAX_DIM];
    if options.use_image_spacing {
        for (s, spacing) in scale.iter_mut().zip(geometry.spacing()) {
            *s = spacing.recip();
        }
    }
    for u in &mut parts {
        for v in u {
            *v = f64::from(*v as f32);
        }
    }
    let len = geometry.len();
    let mut k = 0.0;
    for iteration in 0..options.iterations {
        if iteration % options.conductance_update_interval == 0 {
            let mut total = 0.0;
            for u in &parts {
                for offset in 0..len {
                    let (next, previous) = grid.steps(offset);
                    total += (0..grid.ndim)
                        .map(|a| (0.5 * (u[offset + next[a]] - u[offset - previous[a]])).powi(2))
                        .sum::<f64>();
                }
            }
            k = -2.0 * options.conductance * options.conductance * total / len as f64;
        }
        // For each pixel, the conductance of the faces ahead and behind.
        let faces: Vec<[[f64; MAX_DIM]; 2]> = {
            let mut faces = vec![[[0.0; MAX_DIM]; 2]; len];
            crate::for_each_chunk(&mut faces, |start, chunk| {
                for (pixel, face) in chunk.iter_mut().enumerate() {
                    let mut squared = [[0.0; MAX_DIM]; 2];
                    for u in &parts {
                        let d: Differences = differences(u, &grid, &scale, start + pixel);
                        for i in 0..grid.ndim {
                            squared[0][i] += d.forward[i] * d.forward[i] + d.ahead[i];
                            squared[1][i] += d.back[i] * d.back[i] + d.behind[i];
                        }
                    }
                    *face = squared.map(|side| side.map(|s| conductance(s, k)));
                }
            });
            faces
        };
        for u in &mut parts {
            let next_u = tabulate(len, |offset| {
                let (next, previous) = grid.steps(offset);
                let [ahead, behind] = &faces[offset];
                let change: f64 = (0..grid.ndim)
                    .map(|i| {
                        let forward = (u[offset + next[i]] - u[offset]) * scale[i];
                        let back = (u[offset] - u[offset - previous[i]]) * scale[i];
                        forward * ahead[i] - back * behind[i]
                    })
                    .sum();
                f64::from((u[offset] + options.time_step * change) as f32)
            });
            *u = next_u;
        }
    }
    parts
        .into_iter()
        .map(|u| Image::new(geometry.clone(), u.into_iter().map(|v| v as f32).collect()))
        .collect()
}

/// The difference between the pixels `width` ahead and `width` behind along each
/// axis, one image per axis, as ITK's
/// `DifferenceOfGaussiansGradientImageFilter` computes it: in index space, not
/// divided by any distance, and zero within `width` of the border. ITK's
/// default width is 2.
///
/// # Errors
///
/// If `width` is zero.
pub fn difference_of_gaussians_gradient<T: Pixel>(
    image: &Image<T>,
    width: usize,
) -> Result<Vec<Image<f32>>> {
    if width == 0 {
        return Err(Error::invalid("width must be at least 1"));
    }
    let geometry = image.geometry();
    let grid = Grid::new(geometry);
    let data = to_f64(image);
    (0..grid.ndim)
        .map(|axis| {
            let out = tabulate(geometry.len(), |offset| {
                let index = grid.index(offset);
                let inside =
                    (0..grid.ndim).all(|a| index[a] >= width && grid.size[a] - index[a] > width);
                if inside {
                    let step = width * grid.strides[axis];
                    (data[offset + step] - data[offset - step]) as f32
                } else {
                    0.0
                }
            });
            Image::new(geometry.clone(), out)
        })
        .collect()
}

/// Spreads the gradient of an edge map into the flat regions around it, as
/// ITK's `GradientVectorFlowImageFilter` (C. Xu and J. Prince, 1998).
/// `gradient` holds one image per component, usually the gradient of an edge
/// map; `noise_level` is the weight of the smoothing (ITK's default 200).
///
/// As ITK does, this takes the time step `1 / (2^N noise_level)` in `N`
/// dimensions and ignores the spacing. The iteration diverges, as in ITK, if the
/// squared length of an input vector exceeds about `2^(N+1) noise_level`.
///
/// # Errors
///
/// If there are no components, their grids differ, the noise level is not
/// positive and finite, or there are more than a million iterations.
pub fn gradient_vector_flow<T: Pixel>(
    gradient: &[Image<T>],
    iterations: usize,
    noise_level: f64,
) -> Result<Vec<Image<f32>>> {
    let parts = components_of(gradient)?;
    if !(noise_level > 0.0 && noise_level.is_finite()) {
        return Err(Error::invalid("noise level must be positive and finite"));
    }
    if iterations > 1_000_000 {
        return Err(Error::invalid("more than a million iterations"));
    }
    let geometry = gradient[0].geometry();
    let grid = Grid::new(geometry);
    let len = geometry.len();
    let rate = 0.5f64.powi(grid.ndim as i32);
    let time_step = rate / noise_level;
    let squared: Vec<f64> = (0..len)
        .map(|o| parts.iter().map(|c| c[o] * c[o]).sum())
        .collect();
    parts
        .iter()
        .map(|f| {
            let mut v: Vec<f64> = f.iter().map(|&x| f64::from(x as f32)).collect();
            for _ in 0..iterations {
                v = tabulate(len, |offset| {
                    let (next, previous) = grid.steps(offset);
                    let laplacian: f64 = (0..grid.ndim)
                        .map(|a| v[offset + next[a]] - 2.0 * v[offset] + v[offset - previous[a]])
                        .sum();
                    let b = squared[offset];
                    let value = (1.0 - b * time_step) * v[offset]
                        + rate * laplacian
                        + b * f[offset] * time_step;
                    f64::from(value as f32)
                });
            }
            Image::new(geometry.clone(), v.into_iter().map(|x| x as f32).collect())
        })
        .collect()
}
