//! Discrete Fourier transforms (ITK module `ITKFFT`), with complex images held
//! as two real images.
//!
//! Transforms are unnormalized forward and divided by the number of samples
//! backward, as ITK's are. Every size is transformed; ITK's default (VNL)
//! transforms take only sizes whose prime factors are 2, 3, and 5.

use std::f64::consts::PI;

use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, Result};

use crate::distance_lines::map_lines;

/// A complex image: its real and imaginary parts on one grid.
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexImage {
    /// The real parts.
    pub real: Image<f64>,
    /// The imaginary parts.
    pub imaginary: Image<f64>,
}

/// A complex number, as little of one as the transforms need.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Complex {
    pub(crate) re: f64,
    pub(crate) im: f64,
}

impl Complex {
    pub(crate) fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    pub(crate) fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    pub(crate) fn times(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    pub(crate) fn plus(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    pub(crate) fn minus(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    pub(crate) fn scaled(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    pub(crate) fn norm(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// `exp(-i * angle)`.
fn turn(angle: f64) -> Complex {
    Complex::new(angle.cos(), -angle.sin())
}

/// An in-place transform whose length is a power of two, given the roots of
/// unity of the first half turn.
fn radix2(data: &mut [Complex], roots: &[Complex]) {
    let n = data.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            data.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let step = n / len;
        for block in data.chunks_exact_mut(len) {
            let (low, high) = block.split_at_mut(len / 2);
            for (k, (a, b)) in low.iter_mut().zip(high).enumerate() {
                let t = b.times(roots[k * step]);
                *b = a.minus(t);
                *a = a.plus(t);
            }
        }
        len *= 2;
    }
}

/// A forward transform of one length: radix two, or Bluestein's chirp.
struct Plan {
    n: usize,
    roots: Vec<Complex>,
    /// `exp(-i pi k^2 / n)`, and the transform of its conjugate; empty when
    /// `n` is a power of two.
    chirp: Vec<Complex>,
    filter: Vec<Complex>,
}

impl Plan {
    fn new(n: usize) -> Self {
        let m = if n.is_power_of_two() {
            n
        } else {
            (2 * n - 1).next_power_of_two()
        };
        let roots: Vec<Complex> = (0..m / 2)
            .map(|k| turn(2.0 * PI * k as f64 / m as f64))
            .collect();
        let (mut chirp, mut filter) = (Vec::new(), Vec::new());
        if m != n {
            let period = 2 * n as u128;
            chirp = (0..n)
                .map(|k| turn(PI * ((k as u128 * k as u128) % period) as f64 / n as f64))
                .collect();
            filter = vec![Complex::default(); m];
            for (k, c) in chirp.iter().enumerate() {
                filter[k] = c.conj();
                filter[(m - k) % m] = c.conj();
            }
            radix2(&mut filter, &roots);
        }
        Self {
            n,
            roots,
            chirp,
            filter,
        }
    }

    fn forward(&self, line: &[Complex], out: &mut [Complex]) {
        if self.chirp.is_empty() {
            out.copy_from_slice(line);
            radix2(out, &self.roots);
            return;
        }
        let m = self.filter.len();
        let mut work = vec![Complex::default(); m];
        for ((w, x), c) in work.iter_mut().zip(line).zip(&self.chirp) {
            *w = x.times(*c);
        }
        radix2(&mut work, &self.roots);
        for (w, f) in work.iter_mut().zip(&self.filter) {
            *w = w.times(*f).conj();
        }
        radix2(&mut work, &self.roots);
        for ((o, w), c) in out.iter_mut().zip(&work).zip(&self.chirp) {
            *o = w.conj().scaled(1.0 / m as f64).times(*c);
        }
    }

    fn run(&self, line: &[Complex], out: &mut [Complex], inverse: bool) {
        debug_assert_eq!(line.len(), self.n);
        if inverse {
            let flipped: Vec<Complex> = line.iter().map(|c| c.conj()).collect();
            self.forward(&flipped, out);
            let scale = 1.0 / self.n as f64;
            for o in out {
                *o = o.conj().scaled(scale);
            }
        } else {
            self.forward(line, out);
        }
    }
}

/// Transforms every line along `axis`.
pub(crate) fn transform_axis(
    data: &mut [Complex],
    size: [usize; MAX_DIM],
    axis: usize,
    inverse: bool,
) {
    if size[axis] > 1 {
        let plan = Plan::new(size[axis]);
        map_lines(data, size, axis, |line, out| plan.run(line, out, inverse));
    }
}

/// Transforms along every axis.
pub(crate) fn transform(data: &mut [Complex], size: [usize; MAX_DIM], inverse: bool) {
    for axis in 0..MAX_DIM {
        transform_axis(data, size, axis, inverse);
    }
}

fn real_data<T: Pixel>(image: &Image<T>) -> Vec<Complex> {
    image
        .data()
        .iter()
        .map(|v| Complex::new(v.to_f64(), 0.0))
        .collect()
}

fn complex_data(image: &ComplexImage) -> Result<Vec<Complex>> {
    if !image.real.geometry().same_grid(image.imaginary.geometry()) {
        return Err(Error::invalid(
            "the real and imaginary parts do not occupy the same grid",
        ));
    }
    Ok(image
        .real
        .data()
        .iter()
        .zip(image.imaginary.data())
        .map(|(&re, &im)| Complex::new(re, im))
        .collect())
}

fn split(geometry: &Geometry, data: &[Complex]) -> Result<ComplexImage> {
    Ok(ComplexImage {
        real: Image::new(geometry.clone(), data.iter().map(|c| c.re).collect())?,
        imaginary: Image::new(geometry.clone(), data.iter().map(|c| c.im).collect())?,
    })
}

fn real_part(geometry: &Geometry, data: &[Complex]) -> Result<Image<f64>> {
    Image::new(geometry.clone(), data.iter().map(|c| c.re).collect())
}

fn check_axis(geometry: &Geometry, axis: usize) -> Result<()> {
    if axis < geometry.ndim() {
        Ok(())
    } else {
        Err(Error::invalid(format!(
            "axis {axis} of a {}D image",
            geometry.ndim()
        )))
    }
}

/// The spectrum of a real image (ITK's `ForwardFFTImageFilter`), on the image's
/// grid.
///
/// # Errors
///
/// If the memory cannot be allocated.
pub fn forward_fft<T: Pixel>(image: &Image<T>) -> Result<ComplexImage> {
    let geometry = image.geometry();
    let mut data = real_data(image);
    transform(&mut data, geometry.size4(), false);
    split(geometry, &data)
}

/// The real part of the inverse transform of a full spectrum (ITK's
/// `InverseFFTImageFilter`).
///
/// # Errors
///
/// If the two parts do not occupy the same grid.
pub fn inverse_fft(spectrum: &ComplexImage) -> Result<Image<f64>> {
    let geometry = spectrum.real.geometry();
    let mut data = complex_data(spectrum)?;
    transform(&mut data, geometry.size4(), true);
    real_part(geometry, &data)
}

/// A transform of a complex image, forward or inverse (ITK's
/// `ComplexToComplexFFTImageFilter`).
///
/// # Errors
///
/// If the two parts do not occupy the same grid.
pub fn complex_to_complex_fft(image: &ComplexImage, inverse: bool) -> Result<ComplexImage> {
    let geometry = image.real.geometry();
    let mut data = complex_data(image)?;
    transform(&mut data, geometry.size4(), inverse);
    split(geometry, &data)
}

/// [`forward_fft`] along one axis only (ITK's `Forward1DFFTImageFilter`).
///
/// # Errors
///
/// If the image has no such axis.
pub fn forward_fft_1d<T: Pixel>(image: &Image<T>, axis: usize) -> Result<ComplexImage> {
    let geometry = image.geometry();
    check_axis(geometry, axis)?;
    let mut data = real_data(image);
    transform_axis(&mut data, geometry.size4(), axis, false);
    split(geometry, &data)
}

/// [`inverse_fft`] along one axis only (ITK's `Inverse1DFFTImageFilter`).
///
/// # Errors
///
/// If the image has no such axis or the parts do not occupy the same grid.
pub fn inverse_fft_1d(spectrum: &ComplexImage, axis: usize) -> Result<Image<f64>> {
    let geometry = spectrum.real.geometry();
    check_axis(geometry, axis)?;
    let mut data = complex_data(spectrum)?;
    transform_axis(&mut data, geometry.size4(), axis, true);
    real_part(geometry, &data)
}

/// [`complex_to_complex_fft`] along one axis only (ITK's
/// `ComplexToComplex1DFFTImageFilter`).
///
/// # Errors
///
/// As [`inverse_fft_1d`].
pub fn complex_to_complex_fft_1d(
    image: &ComplexImage,
    axis: usize,
    inverse: bool,
) -> Result<ComplexImage> {
    let geometry = image.real.geometry();
    check_axis(geometry, axis)?;
    let mut data = complex_data(image)?;
    transform_axis(&mut data, geometry.size4(), axis, inverse);
    split(geometry, &data)
}

/// The grid of the non-redundant half of a spectrum: `n / 2 + 1` samples along
/// the first axis.
fn resized_first(geometry: &Geometry, first: usize) -> Result<Geometry> {
    let mut size = geometry.size().to_vec();
    size[0] = first;
    Geometry::new(&size)?
        .with_spacing(geometry.spacing())?
        .with_origin(geometry.origin())?
        .with_direction(&geometry.direction())
}

/// The first half along the first axis of a full spectrum (ITK's
/// `FullToHalfHermitianImageFilter`).
///
/// # Errors
///
/// If the parts do not occupy the same grid.
pub fn full_to_half_hermitian(spectrum: &ComplexImage) -> Result<ComplexImage> {
    let geometry = spectrum.real.geometry();
    let data = complex_data(spectrum)?;
    let n = geometry.size()[0];
    let half: Vec<Complex> = data
        .chunks_exact(n)
        .flat_map(|line| line[..n / 2 + 1].to_vec())
        .collect();
    split(&resized_first(geometry, n / 2 + 1)?, &half)
}

/// The full spectrum of a real image from its first half, by Hermitian symmetry
/// (ITK's `HalfToFullHermitianImageFilter`). `odd` says that the full first
/// axis has an odd length (`ActualXDimensionIsOdd`).
///
/// # Errors
///
/// If the parts do not occupy the same grid, or the size cannot be that of a
/// half spectrum.
pub fn half_to_full_hermitian(half: &ComplexImage, odd: bool) -> Result<ComplexImage> {
    let geometry = half.real.geometry();
    let data = complex_data(half)?;
    let m = geometry.size()[0];
    let n = (2 * m + usize::from(odd))
        .checked_sub(2)
        .filter(|&n| n > 0)
        .ok_or_else(|| Error::invalid("a half spectrum of one sample is of an odd length"))?;
    let full = resized_first(geometry, n)?;
    let size = full.size4();
    let mut out = Vec::new();
    out.try_reserve_exact(full.len())
        .map_err(|_| Error::invalid("cannot allocate the spectrum"))?;
    for p in 0..full.len() {
        let index = full.index_of(p);
        let mirrored = index[0] >= m;
        let (mut offset, mut stride) = (0, 1);
        for a in 0..MAX_DIM {
            let i = if mirrored {
                (size[a] - index[a]) % size[a]
            } else {
                index[a]
            };
            offset += i * stride;
            stride *= geometry.size4()[a];
        }
        out.push(if mirrored {
            data[offset].conj()
        } else {
            data[offset]
        });
    }
    split(&full, &out)
}

/// The first half of the spectrum of a real image (ITK's
/// `RealToHalfHermitianForwardFFTImageFilter`). The result keeps the image's
/// spacing, origin, and direction; ITK's does not.
///
/// # Errors
///
/// If the memory cannot be allocated.
pub fn real_to_half_hermitian_forward_fft<T: Pixel>(image: &Image<T>) -> Result<ComplexImage> {
    full_to_half_hermitian(&forward_fft(image)?)
}

/// A real image from the first half of its spectrum (ITK's
/// `HalfHermitianToRealInverseFFTImageFilter`).
///
/// # Errors
///
/// As [`half_to_full_hermitian`].
pub fn half_hermitian_to_real_inverse_fft(half: &ComplexImage, odd: bool) -> Result<Image<f64>> {
    inverse_fft(&half_to_full_hermitian(half, odd)?)
}

/// Rotates every axis by half its length, which takes the zero frequency to the
/// middle (ITK's `FFTShiftImageFilter`); `inverse` undoes it.
///
/// # Errors
///
/// If the memory cannot be allocated.
pub fn fft_shift<T: Pixel>(image: &Image<T>, inverse: bool) -> Result<Image<T>> {
    let geometry = image.geometry();
    let size = geometry.size4();
    let strides = geometry.strides();
    let shift: [usize; MAX_DIM] = std::array::from_fn(|a| {
        if inverse {
            size[a] / 2
        } else {
            size[a] - size[a] / 2
        }
    });
    Image::from_fn(geometry.clone(), |index| {
        let from: usize = (0..MAX_DIM)
            .map(|a| (index[a] + shift[a]) % size[a] * strides[a])
            .sum();
        image.data()[from]
    })
}

/// What lies beyond the edge of a padded or convolved image.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Boundary {
    /// The edge pixel repeated (ITK's `ZeroFluxNeumannBoundaryCondition`, its
    /// default).
    #[default]
    ZeroFluxNeumann,
    /// One value everywhere (`ConstantBoundaryCondition`).
    Constant(f64),
    /// The image repeated (`PeriodicBoundaryCondition`).
    Periodic,
}

impl Boundary {
    /// The index a position outside `0..n` reads, if it reads the image.
    pub(crate) fn index(self, i: isize, n: usize) -> Option<usize> {
        if i >= 0 && (i as usize) < n {
            return Some(i as usize);
        }
        match self {
            Self::ZeroFluxNeumann => Some(if i < 0 { 0 } else { n - 1 }),
            Self::Periodic => Some(i.rem_euclid(n as isize) as usize),
            Self::Constant(_) => None,
        }
    }

    pub(crate) fn outside(self) -> f64 {
        match self {
            Self::Constant(v) => v,
            _ => 0.0,
        }
    }
}

/// The smallest length from `n` up with no prime factor above `greatest`.
pub(crate) fn good_length(n: usize, greatest: usize) -> Result<usize> {
    if greatest < 2 {
        return Ok(n);
    }
    let fits = |mut m: usize| {
        let mut p = 2;
        while p <= greatest && m > 1 {
            if m.is_multiple_of(p) {
                m /= p;
            } else {
                p += 1;
            }
        }
        m == 1
    };
    let limit = n
        .checked_next_power_of_two()
        .ok_or_else(|| Error::invalid("the padded size is too large"))?;
    Ok((n..limit).find(|&m| fits(m)).unwrap_or(limit))
}

/// Pads an image until no axis length has a prime factor above
/// `greatest_prime_factor` (ITK's `FFTPadImageFilter`; its default is 5). Half
/// of the padding, rounded down, goes before the image, whose pixels keep their
/// places in physical space.
///
/// # Errors
///
/// If the padded image is too large.
pub fn fft_pad<T: Pixel>(
    image: &Image<T>,
    greatest_prime_factor: usize,
    boundary: Boundary,
) -> Result<Image<T>> {
    let geometry = image.geometry();
    let ndim = geometry.ndim();
    let size = geometry
        .size()
        .iter()
        .map(|&n| good_length(n, greatest_prime_factor))
        .collect::<Result<Vec<_>>>()?;
    let lower: [usize; MAX_DIM] = std::array::from_fn(|a| {
        if a < ndim {
            (size[a] - geometry.size()[a]) / 2
        } else {
            0
        }
    });
    let start: Vec<f64> = lower[..ndim].iter().map(|&l| -(l as f64)).collect();
    let out = Geometry::new(&size)?
        .with_spacing(geometry.spacing())?
        .with_origin(&geometry.index_to_point(&start)[..ndim])?
        .with_direction(&geometry.direction())?;
    let strides = geometry.strides();
    let old = geometry.size4();
    let fill = T::from_f64(boundary.outside());
    Image::from_fn(out, |index| {
        let mut from = 0;
        for a in 0..MAX_DIM {
            let i = index[a] as isize - lower[a] as isize;
            match boundary.index(i, old[a]) {
                Some(i) => from += i * strides[a],
                None => return fill,
            }
        }
        image.data()[from]
    })
}
