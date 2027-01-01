//! Sampling an image between pixel centres.

use crate::{Image, MAX_DIM, Pixel, Point};

/// How to read a value between pixel centres.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Interpolation {
    /// The nearest pixel. Use for label maps.
    Nearest,
    /// Multilinear interpolation.
    #[default]
    Linear,
}

/// The value at a continuous index, or `None` outside the image. The image
/// extends half a pixel past its outermost pixel centres, as in ITK.
#[must_use]
pub fn sample<T: Pixel>(image: &Image<T>, index: &Point, method: Interpolation) -> Option<f64> {
    let geometry = image.geometry();
    let ndim = geometry.ndim();
    let size = geometry.size4();
    for a in 0..ndim {
        // Written so that a NaN index is outside.
        let inside = index[a] >= -0.5 && index[a] < size[a] as f64 - 0.5;
        if !inside {
            return None;
        }
    }
    let strides = geometry.strides();
    let data = image.data();
    match method {
        Interpolation::Nearest => {
            let offset = (0..ndim)
                .map(|a| {
                    let i = (index[a] + 0.5).floor().max(0.0) as usize;
                    i.min(size[a] - 1) * strides[a]
                })
                .sum::<usize>();
            Some(data[offset].to_f64())
        }
        Interpolation::Linear => {
            let mut low = [0usize; MAX_DIM];
            let mut high = [0usize; MAX_DIM];
            let mut fraction = [0.0; MAX_DIM];
            for a in 0..ndim {
                let x = index[a].clamp(0.0, (size[a] - 1) as f64);
                let floor = x.floor();
                fraction[a] = x - floor;
                low[a] = floor as usize * strides[a];
                high[a] = (floor as usize + 1).min(size[a] - 1) * strides[a];
            }
            let mut value = 0.0;
            for corner in 0..1usize << ndim {
                let mut weight = 1.0;
                let mut offset = 0;
                for a in 0..ndim {
                    if corner >> a & 1 == 1 {
                        weight *= fraction[a];
                        offset += high[a];
                    } else {
                        weight *= 1.0 - fraction[a];
                        offset += low[a];
                    }
                }
                if weight > 0.0 {
                    value += weight * data[offset].to_f64();
                }
            }
            Some(value)
        }
    }
}
