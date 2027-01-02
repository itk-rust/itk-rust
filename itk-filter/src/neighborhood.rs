use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, Result};

use crate::parallel::for_each_chunk;

/// Convolves every line along `axis` with a centred kernel of odd length.
fn convolve(data: &[f64], geometry: &Geometry, axis: usize, kernel: &[f64]) -> Vec<f64> {
    let n = geometry.size4()[axis];
    let stride = geometry.strides()[axis];
    let radius = kernel.len() / 2;
    let mut out = vec![0.0; data.len()];
    for (offset, o) in out.iter_mut().enumerate() {
        let i = offset / stride % n;
        let line = offset - i * stride;
        *o = kernel
            .iter()
            .enumerate()
            .map(|(k, w)| {
                let j = (i + k).saturating_sub(radius).min(n - 1);
                w * data[line + j * stride]
            })
            .sum();
    }
    out
}

fn to_f64<T: Pixel>(image: &Image<T>) -> Vec<f64> {
    image.data().iter().map(|v| v.to_f64()).collect()
}

fn output<T: Pixel>(geometry: &Geometry, data: &[f64]) -> Result<Image<T>> {
    Image::new(
        geometry.clone(),
        data.iter().map(|&v| T::from_f64(v)).collect(),
    )
}

/// Gaussian smoothing with a standard deviation in physical units
/// (millimetres), as ITK measures it. Separable, truncated at four sigma.
///
/// # Errors
///
/// If `sigma` is negative, not finite, or very large against the spacing.
pub fn gaussian<T: Pixel>(image: &Image<T>, sigma: f64) -> Result<Image<f32>> {
    if !(sigma >= 0.0 && sigma.is_finite()) {
        return Err(Error::invalid("sigma must be zero or positive"));
    }
    let geometry = image.geometry();
    let mut data = to_f64(image);
    for axis in 0..geometry.ndim() {
        let s = sigma / geometry.spacing()[axis];
        if s <= 0.0 || geometry.size()[axis] == 1 {
            continue;
        }
        if s > 1000.0 {
            return Err(Error::invalid("sigma exceeds 1000 pixels"));
        }
        let radius = (4.0 * s).ceil() as i64;
        let mut kernel: Vec<f64> = (-radius..=radius)
            .map(|x| (-0.5 * (x as f64 / s).powi(2)).exp())
            .collect();
        let total: f64 = kernel.iter().sum();
        for w in &mut kernel {
            *w /= total;
        }
        data = convolve(&data, geometry, axis, &kernel);
    }
    output(geometry, &data)
}

fn check_radius(radius: usize) -> Result<()> {
    if radius > 64 {
        Err(Error::invalid("radius exceeds 64 pixels"))
    } else {
        Ok(())
    }
}

/// The mean of a box of `2 * radius + 1` pixels on each side. An integer mean is
/// rounded to nearest; ITK's `MeanImageFilter` truncates it.
///
/// # Errors
///
/// If the radius exceeds 64.
pub fn mean<T: Pixel>(image: &Image<T>, radius: usize) -> Result<Image<T>> {
    check_radius(radius)?;
    let geometry = image.geometry();
    let width = 2 * radius + 1;
    let kernel = vec![1.0 / width as f64; width];
    let mut data = to_f64(image);
    for axis in 0..geometry.ndim() {
        data = convolve(&data, geometry, axis, &kernel);
    }
    output(geometry, &data)
}

/// The median of a box of `2 * radius + 1` pixels on each side.
///
/// # Errors
///
/// If the neighbourhood is larger than about a million pixels.
pub fn median<T: Pixel>(image: &Image<T>, radius: usize) -> Result<Image<T>> {
    check_radius(radius)?;
    let geometry = image.geometry();
    let ndim = geometry.ndim();
    let size = geometry.size4();
    let strides = geometry.strides();
    let width = 2 * radius + 1;
    let count = width
        .checked_pow(ndim as u32)
        .filter(|&n| n <= 1 << 20)
        .ok_or_else(|| Error::invalid("median neighbourhood is too large"))?;
    let mut out = Image::filled(geometry.clone(), T::default())?;
    for_each_chunk(out.data_mut(), |start, chunk| {
        let mut window = vec![0.0; count];
        for (pixel, o) in chunk.iter_mut().enumerate() {
            let index = geometry.index_of(start + pixel);
            for (k, slot) in window.iter_mut().enumerate() {
                let mut rest = k;
                let mut offset = 0;
                for a in 0..MAX_DIM {
                    let i = if a < ndim {
                        let i = (index[a] + rest % width).saturating_sub(radius);
                        rest /= width;
                        i.min(size[a] - 1)
                    } else {
                        0
                    };
                    offset += i * strides[a];
                }
                *slot = image.data()[offset].to_f64();
            }
            let (_, middle, _) = window.select_nth_unstable_by(count / 2, f64::total_cmp);
            *o = T::from_f64(*middle);
        }
    });
    Ok(out)
}

/// The gradient per millimetre in physical (LPS) coordinates, one image per
/// axis, by central differences (one-sided at the border, where ITK repeats the
/// edge pixel and so reports half the slope).
///
/// # Errors
///
/// If memory cannot be allocated.
pub fn gradient<T: Pixel>(image: &Image<T>) -> Result<Vec<Image<f32>>> {
    let geometry = image.geometry();
    let ndim = geometry.ndim();
    let size = geometry.size4();
    let strides = geometry.strides();
    let mut out = vec![Image::filled(geometry.clone(), 0.0f32)?; ndim];
    for offset in 0..geometry.len() {
        let index = geometry.index_of(offset);
        let mut g = [0.0; MAX_DIM];
        for a in 0..ndim {
            let low = if index[a] > 0 {
                offset - strides[a]
            } else {
                offset
            };
            let high = if index[a] + 1 < size[a] {
                offset + strides[a]
            } else {
                offset
            };
            if high > low {
                let steps = ((high - low) / strides[a]) as f64;
                g[a] = (image.data()[high].to_f64() - image.data()[low].to_f64()) / steps;
            }
        }
        let physical = geometry.index_gradient_to_physical(&g);
        for (a, component) in out.iter_mut().enumerate() {
            component.data_mut()[offset] = physical[a] as f32;
        }
    }
    Ok(out)
}

/// The length of the gradient per millimetre, after optional Gaussian
/// smoothing (`sigma` in millimetres, zero for none). Differences are one-sided
/// at the border, as in [`gradient`], so border values differ from ITK's.
///
/// # Errors
///
/// As [`gaussian`].
pub fn gradient_magnitude<T: Pixel>(image: &Image<T>, sigma: f64) -> Result<Image<f32>> {
    let components = gradient(&gaussian(image, sigma)?)?;
    let mut out = Image::filled(image.geometry().clone(), 0.0f32)?;
    for (offset, o) in out.data_mut().iter_mut().enumerate() {
        *o = components
            .iter()
            .map(|c| c.data()[offset].powi(2))
            .sum::<f32>()
            .sqrt();
    }
    Ok(out)
}

/// The sum of second derivatives per square millimetre along the image axes.
///
/// # Errors
///
/// If memory cannot be allocated.
pub fn laplacian<T: Pixel>(image: &Image<T>) -> Result<Image<f32>> {
    let geometry = image.geometry();
    let data = to_f64(image);
    let mut total = vec![0.0; data.len()];
    for axis in 0..geometry.ndim() {
        let w = geometry.spacing()[axis].powi(-2);
        let second = convolve(&data, geometry, axis, &[w, -2.0 * w, w]);
        for (t, s) in total.iter_mut().zip(second) {
            *t += s;
        }
    }
    output(geometry, &total)
}
