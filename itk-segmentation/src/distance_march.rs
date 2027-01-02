//! Fast marching (ITK module `ITKFastMarching`): arrival times of a front that
//! moves through a speed image, by the first-order upwind scheme.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, Result};

/// The arrival time of a pixel the front has not reached: half the largest
/// `f32`, as ITK's.
pub const UNREACHED: f32 = f32::MAX / 2.0;

/// Where the front starts: a pixel and its time.
#[derive(Clone, Debug, PartialEq)]
pub struct Seed {
    /// The pixel's index.
    pub index: Vec<usize>,
    /// Its arrival time.
    pub value: f64,
}

/// Settings of [`fast_marching`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FastMarchingOptions {
    /// Stop when the next arrival time exceeds this (`StoppingValue`). Pixels
    /// next to the front then keep their tentative times.
    pub stopping_value: f64,
    /// Speeds are divided by this (`NormalizationFactor`).
    pub normalization_factor: f64,
}

impl Default for FastMarchingOptions {
    fn default() -> Self {
        Self {
            stopping_value: f64::from(UNREACHED),
            normalization_factor: 1.0,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum State {
    Far,
    /// Has a tentative time.
    Near,
    /// A trial seed, whose time is never recomputed.
    Seed,
    Done,
}

#[derive(Clone, Copy)]
struct Front {
    time: f32,
    pixel: usize,
}

impl Ord for Front {
    fn cmp(&self, other: &Self) -> Ordering {
        self.time
            .total_cmp(&other.time)
            .then(self.pixel.cmp(&other.pixel))
    }
}

impl PartialOrd for Front {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Front {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Front {}

/// An accepted neighbour used to solve for a pixel.
#[derive(Clone, Copy, Default)]
struct Upwind {
    time: f64,
    axis: usize,
    pixel: usize,
}

struct March<'a, T: Pixel> {
    speed: &'a Image<T>,
    size: [usize; MAX_DIM],
    strides: [usize; MAX_DIM],
    time: Vec<f32>,
    state: Vec<State>,
    /// Values carried along with the front, if any.
    extension: Vec<f64>,
    gradient: Vec<Vec<f32>>,
    heap: BinaryHeap<Reverse<Front>>,
    normalization: f64,
}

fn offset_of(geometry: &Geometry, seed: &Seed) -> Result<usize> {
    if !seed.value.is_finite() {
        return Err(Error::invalid("a seed's time is not finite"));
    }
    geometry
        .offset(&seed.index)
        .ok_or_else(|| Error::invalid(format!("seed {:?} is outside the image", seed.index)))
}

impl<T: Pixel> March<'_, T> {
    fn neighbors(&self, p: usize, axis: usize) -> [Option<usize>; 2] {
        let i = p / self.strides[axis] % self.size[axis];
        [
            (i > 0).then(|| p - self.strides[axis]),
            (i + 1 < self.size[axis]).then(|| p + self.strides[axis]),
        ]
    }

    fn update(&mut self, q: usize) {
        let geometry = self.speed.geometry();
        let speed = self.speed.data()[q].to_f64() / self.normalization;
        if speed <= 0.0 {
            return;
        }
        let mut upwind = [Upwind::default(); MAX_DIM];
        let mut found = 0;
        for axis in 0..geometry.ndim() {
            let mut best: Option<Upwind> = None;
            for r in self.neighbors(q, axis).into_iter().flatten() {
                let time = f64::from(self.time[r]);
                if self.state[r] == State::Done && best.is_none_or(|b| time < b.time) {
                    best = Some(Upwind {
                        time,
                        axis,
                        pixel: r,
                    });
                }
            }
            if let Some(b) = best {
                upwind[found] = b;
                found += 1;
            }
        }
        upwind[..found].sort_by(|a, b| a.time.total_cmp(&b.time));
        // Solve sum(((t - t_i) / h_i)^2) = 1 / speed^2, adding axes while
        // the front could have come from them.
        let (mut aa, mut bb, mut cc) = (0.0, 0.0, -1.0 / (speed * speed));
        let mut solution = f64::from(UNREACHED);
        let mut used = 0;
        for u in &upwind[..found] {
            if solution < u.time {
                break;
            }
            let h = geometry.spacing()[u.axis];
            let weight = 1.0 / (h * h);
            aa += weight;
            bb += u.time * weight;
            cc += u.time * u.time * weight;
            let discriminant: f64 = bb * bb - aa * cc;
            if discriminant < 0.0 {
                break;
            }
            solution = (discriminant.sqrt() + bb) / aa;
            used += 1;
        }
        if solution >= f64::from(UNREACHED) {
            return;
        }
        self.time[q] = solution as f32;
        self.state[q] = State::Near;
        if !self.extension.is_empty() {
            // Keep the value constant along the gradient of the time.
            let (mut sum, mut weights) = (0.0, 0.0);
            for u in &upwind[..used] {
                let h = geometry.spacing()[u.axis];
                let w = (solution - u.time).max(0.0) / (h * h);
                sum += w * self.extension[u.pixel];
                weights += w;
            }
            self.extension[q] = if weights > 0.0 {
                sum / weights
            } else {
                upwind.first().map_or(0.0, |u| self.extension[u.pixel])
            };
        }
        self.heap.push(Reverse(Front {
            time: self.time[q],
            pixel: q,
        }));
    }

    fn upwind_gradient(&mut self, p: usize) {
        let geometry = self.speed.geometry();
        for axis in 0..self.gradient.len() {
            let [low, high] = self
                .neighbors(p, axis)
                .map(|r| r.filter(|&r| self.state[r] == State::Done));
            let here = f64::from(self.time[p]);
            let backward = low.map_or(0.0, |r| here - f64::from(self.time[r]));
            let forward = high.map_or(0.0, |r| f64::from(self.time[r]) - here);
            let slope = if backward.max(-forward) < 0.0 {
                0.0
            } else if backward > -forward {
                backward
            } else {
                forward
            };
            self.gradient[axis][p] = (slope / geometry.spacing()[axis]) as f32;
        }
    }

    fn run(&mut self, stopping_value: f64) {
        while let Some(Reverse(front)) = self.heap.pop() {
            let p = front.pixel;
            if self.state[p] == State::Done || self.time[p] != front.time {
                continue;
            }
            if f64::from(front.time) > stopping_value {
                break;
            }
            self.state[p] = State::Done;
            if !self.gradient.is_empty() {
                self.upwind_gradient(p);
            }
            for axis in 0..self.speed.geometry().ndim() {
                for q in self.neighbors(p, axis).into_iter().flatten() {
                    if matches!(self.state[q], State::Far | State::Near) {
                        self.update(q);
                    }
                }
            }
        }
    }
}

fn march<'a, T: Pixel>(
    speed: &'a Image<T>,
    trial: &[Seed],
    alive: &[Seed],
    options: FastMarchingOptions,
    extension: Option<(&[f64], &[f64])>,
    gradient: bool,
) -> Result<March<'a, T>> {
    let geometry = speed.geometry();
    crate::distance_lines::distance_spacing(geometry, true)?;
    if !speed
        .data()
        .iter()
        .all(|v| v.to_f64() >= 0.0 && v.to_f64().is_finite())
    {
        return Err(Error::invalid("speeds must be zero or positive and finite"));
    }
    if !(options.normalization_factor > 0.0 && options.normalization_factor.is_finite()) {
        return Err(Error::invalid("the normalization factor must be positive"));
    }
    if options.stopping_value.is_nan() {
        return Err(Error::invalid("the stopping value is not a number"));
    }
    let n = geometry.len();
    let mut m = March {
        speed,
        size: geometry.size4(),
        strides: geometry.strides(),
        time: vec![UNREACHED; n],
        state: vec![State::Far; n],
        extension: Vec::new(),
        gradient: if gradient {
            vec![vec![0.0; n]; geometry.ndim()]
        } else {
            Vec::new()
        },
        heap: BinaryHeap::new(),
        normalization: options.normalization_factor,
    };
    if let Some((trial_values, alive_values)) = extension {
        if trial_values.len() != trial.len() || alive_values.len() != alive.len() {
            return Err(Error::invalid("each seed needs one extension value"));
        }
        m.extension = vec![0.0; n];
        for (seed, &v) in alive
            .iter()
            .zip(alive_values)
            .chain(trial.iter().zip(trial_values))
        {
            m.extension[offset_of(geometry, seed)?] = v;
        }
    }
    for seed in alive {
        let p = offset_of(geometry, seed)?;
        m.time[p] = seed.value as f32;
        m.state[p] = State::Done;
    }
    for seed in trial {
        let p = offset_of(geometry, seed)?;
        m.time[p] = seed.value as f32;
        m.state[p] = State::Seed;
        m.heap.push(Reverse(Front {
            time: m.time[p],
            pixel: p,
        }));
    }
    m.run(options.stopping_value);
    Ok(m)
}

/// Arrival times of a front that starts at the trial seeds and moves through
/// `speed` (ITK's `FastMarchingImageFilter`).
///
/// Only `trial` seeds start the front; `alive` seeds are times already known,
/// which the front neither changes nor starts from. A pixel of speed zero, or
/// one not reached, is [`UNREACHED`]. Distances use the image spacing.
///
/// Unlike ITK, a seed outside the image is an error, as are negative speeds.
///
/// # Errors
///
/// As above, and if the axes are not perpendicular unit vectors.
pub fn fast_marching<T: Pixel>(
    speed: &Image<T>,
    trial: &[Seed],
    alive: &[Seed],
    options: FastMarchingOptions,
) -> Result<Image<f32>> {
    let m = march(speed, trial, alive, options, None, false)?;
    Image::new(speed.geometry().clone(), m.time)
}

/// [`fast_marching`] that also returns the upwind gradient of the arrival time
/// at every accepted pixel, per millimetre along each index axis (ITK's
/// `FastMarchingUpwindGradientImageFilter`, without its target points).
///
/// # Errors
///
/// As [`fast_marching`].
pub fn fast_marching_upwind_gradient<T: Pixel>(
    speed: &Image<T>,
    trial: &[Seed],
    alive: &[Seed],
    options: FastMarchingOptions,
) -> Result<(Image<f32>, Vec<Image<f32>>)> {
    let m = march(speed, trial, alive, options, None, true)?;
    let geometry = speed.geometry();
    let gradient = m
        .gradient
        .into_iter()
        .map(|g| Image::new(geometry.clone(), g))
        .collect::<Result<_>>()?;
    Ok((Image::new(geometry.clone(), m.time)?, gradient))
}

/// [`fast_marching`] that carries a value from each seed outwards with the
/// front, constant along the gradient of the arrival time (ITK's
/// `FastMarchingExtensionImageFilter` with one auxiliary variable).
///
/// The values are kept as `f64`. ITK keeps them in the auxiliary pixel type,
/// truncating at every step when that is an integer, and weighs the neighbours
/// without the spacing; the weights here include it, so the two differ for
/// anisotropic spacing.
///
/// # Errors
///
/// As [`fast_marching`], and if the values do not match the seeds.
pub fn fast_marching_extension<T: Pixel>(
    speed: &Image<T>,
    trial: &[Seed],
    trial_values: &[f64],
    alive: &[Seed],
    alive_values: &[f64],
    options: FastMarchingOptions,
) -> Result<(Image<f32>, Image<f64>)> {
    let values = Some((trial_values, alive_values));
    let m = march(speed, trial, alive, options, values, false)?;
    let geometry = speed.geometry();
    Ok((
        Image::new(geometry.clone(), m.time)?,
        Image::new(geometry.clone(), m.extension)?,
    ))
}
