//! What the smoothing and feature filters share: line and pixel loops.

use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, Result};

use crate::for_each_chunk;

pub(crate) fn to_f64<T: Pixel>(image: &Image<T>) -> Vec<f64> {
    image.data().iter().map(|v| v.to_f64()).collect()
}

pub(crate) fn to_f32(geometry: &Geometry, data: &[f64]) -> Result<Image<f32>> {
    Image::new(geometry.clone(), data.iter().map(|&v| v as f32).collect())
}

/// One value for every axis: either one given for all, or one given for each.
pub(crate) fn per_axis(values: &[f64], ndim: usize, what: &str) -> Result<[f64; MAX_DIM]> {
    let mut out = [0.0; MAX_DIM];
    match values.len() {
        1 => out[..ndim].fill(values[0]),
        n if n == ndim => out[..ndim].copy_from_slice(values),
        n => {
            return Err(Error::invalid(format!(
                "{what} needs 1 or {ndim} values, got {n}"
            )));
        }
    }
    Ok(out)
}

/// The value of `f` at every buffer position, on all processors.
pub(crate) fn tabulate<T: Pixel>(len: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut out = vec![T::default(); len];
    for_each_chunk(&mut out, |start, chunk| {
        for (k, o) in chunk.iter_mut().enumerate() {
            *o = f(start + k);
        }
    });
    out
}

/// Replaces every line of `data` along `axis` by what `filter` makes of it.
pub(crate) fn filter_lines(
    data: &mut [f64],
    geometry: &Geometry,
    axis: usize,
    filter: impl Fn(&[f64], &mut [f64]) + Sync,
) {
    let n = geometry.size4()[axis];
    let stride = geometry.strides()[axis];
    let first = |line: usize| line / stride * stride * n + line % stride;
    // The lines end to end, so that a chunk of work is made of whole lines.
    let mut lines = vec![0.0; data.len()];
    let input: &[f64] = data;
    for_each_chunk(&mut lines, |start, chunk| {
        let mut line = vec![0.0; n];
        let mut out = vec![0.0; n];
        let mut done = 0;
        while done < chunk.len() {
            let position = start + done;
            let skip = position % n;
            let count = (n - skip).min(chunk.len() - done);
            let base = first(position / n);
            for (i, v) in line.iter_mut().enumerate() {
                *v = input[base + i * stride];
            }
            filter(&line, &mut out);
            chunk[done..done + count].copy_from_slice(&out[skip..skip + count]);
            done += count;
        }
    });
    for (l, line) in lines.chunks_exact(n).enumerate() {
        let base = first(l);
        for (i, &v) in line.iter().enumerate() {
            data[base + i * stride] = v;
        }
    }
}

/// Replaces each pixel by `sum(kernel[k] * data[x + k - radius])` along `axis`,
/// repeating the edge pixel. The kernel has odd length.
pub(crate) fn correlate(data: &mut [f64], geometry: &Geometry, axis: usize, kernel: &[f64]) {
    let radius = kernel.len() / 2;
    filter_lines(data, geometry, axis, |line, out| {
        let last = line.len() - 1;
        for (i, o) in out.iter_mut().enumerate() {
            *o = kernel
                .iter()
                .enumerate()
                .map(|(k, w)| w * line[(i + k).saturating_sub(radius).min(last)])
                .sum();
        }
    });
}

/// The offsets of the pixels around one, repeating the edge pixel past the
/// border.
#[derive(Clone, Copy)]
pub(crate) struct Grid {
    pub ndim: usize,
    pub size: [usize; MAX_DIM],
    pub strides: [usize; MAX_DIM],
}

impl Grid {
    pub fn new(geometry: &Geometry) -> Self {
        Self {
            ndim: geometry.ndim(),
            size: geometry.size4(),
            strides: geometry.strides(),
        }
    }

    pub fn index(&self, mut offset: usize) -> [usize; MAX_DIM] {
        let mut index = [0; MAX_DIM];
        for (i, &s) in index.iter_mut().zip(&self.size) {
            *i = offset % s;
            offset /= s;
        }
        index
    }

    /// The buffer position of `index + delta`, moved inside the image.
    pub fn clamped(&self, index: &[usize; MAX_DIM], delta: &[isize; MAX_DIM]) -> usize {
        let mut offset = 0;
        for a in 0..MAX_DIM {
            let i = index[a]
                .saturating_add_signed(delta[a])
                .min(self.size[a] - 1);
            offset += i * self.strides[a];
        }
        offset
    }

    /// The steps to the next and previous pixel along each axis, zero where
    /// there is none.
    pub fn steps(&self, offset: usize) -> ([usize; MAX_DIM], [usize; MAX_DIM]) {
        let index = self.index(offset);
        let mut forward = [0; MAX_DIM];
        let mut back = [0; MAX_DIM];
        for a in 0..self.ndim {
            if index[a] + 1 < self.size[a] {
                forward[a] = self.strides[a];
            }
            if index[a] > 0 {
                back[a] = self.strides[a];
            }
        }
        (forward, back)
    }
}

/// All offsets of a box of the given radius, the first axis varying fastest.
///
/// Refuses a box of more than about a million pixels.
pub(crate) fn box_offsets(radius: &[usize]) -> Result<Vec<[isize; MAX_DIM]>> {
    let count = radius
        .iter()
        .try_fold(1usize, |n, &r| {
            n.checked_mul(r.checked_mul(2)?.checked_add(1)?)
        })
        .filter(|&n| n <= 1 << 20)
        .ok_or_else(|| Error::invalid("neighbourhood is too large"))?;
    Ok((0..count)
        .map(|mut k| {
            let mut delta = [0isize; MAX_DIM];
            for (d, &r) in delta.iter_mut().zip(radius) {
                *d = (k % (2 * r + 1)) as isize - r as isize;
                k /= 2 * r + 1;
            }
            delta
        })
        .collect())
}
