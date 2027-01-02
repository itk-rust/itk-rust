//! Flat structuring elements.

use itk_core::{Error, Image, MAX_DIM, Pixel, Result};
use itk_filter::for_each_chunk;

use crate::morphology_grid::{Grid, buffer};

/// The largest radius along one axis, as for the other morphology in this crate.
const MAX_RADIUS: usize = 64;
/// The largest number of pixels in the bounding box of an element.
const MAX_ELEMENTS: usize = 1 << 22;

/// A run of element pixels along axis 0, centred on it.
#[derive(Clone, Copy, Debug)]
struct Line {
    /// The offset along axes 1 and above; component 0 is zero.
    step: [isize; MAX_DIM],
    half_width: usize,
}

/// A flat (binary) structuring element with a radius in pixels for each axis,
/// after ITK's `FlatStructuringElement`.
///
/// Only the `Box`, `Ball`, and `Cross` shapes are provided; ITK's annulus,
/// polygon, and image-defined elements are not. A filter refuses an element
/// whose number of axes differs from the image's.
#[derive(Clone, Debug)]
pub struct FlatStructuringElement {
    radius: Vec<usize>,
    lines: Vec<Line>,
}

impl FlatStructuringElement {
    /// Builds an element from the half width of the run along axis 0 at each
    /// offset in the other axes (`None` where there is no run).
    fn build(radius: &[usize], half_width: impl Fn(&[isize]) -> Option<usize>) -> Result<Self> {
        let ndim = radius.len();
        if ndim == 0 || ndim > MAX_DIM {
            return Err(Error::invalid(format!(
                "a structuring element needs 1 to {MAX_DIM} radii, got {ndim}"
            )));
        }
        radius
            .iter()
            .try_fold(1usize, |n, &r| {
                if r > MAX_RADIUS {
                    return None;
                }
                n.checked_mul(2 * r + 1)
            })
            .filter(|&n| n <= MAX_ELEMENTS)
            .ok_or_else(|| Error::invalid("structuring element is too large"))?;
        let rows: usize = radius[1..].iter().map(|&r| 2 * r + 1).product();
        let mut lines = Vec::new();
        for mut k in 0..rows {
            let mut step = [0isize; MAX_DIM];
            for (a, &r) in radius.iter().enumerate().skip(1) {
                step[a] = (k % (2 * r + 1)) as isize - r as isize;
                k /= 2 * r + 1;
            }
            if let Some(half_width) = half_width(&step[..ndim]) {
                lines.push(Line { step, half_width });
            }
        }
        Ok(Self {
            radius: radius.to_vec(),
            lines,
        })
    }

    /// Every pixel within `radius` along each axis (ITK's
    /// `FlatStructuringElement::Box`).
    ///
    /// # Errors
    ///
    /// If there are zero or more than four radii, or the element is too large.
    pub fn box_(radius: &[usize]) -> Result<Self> {
        let width = radius.first().copied().unwrap_or(0);
        Self::build(radius, |_| Some(width))
    }

    /// The centre and the arms along each axis (ITK's
    /// `FlatStructuringElement::Cross`).
    ///
    /// # Errors
    ///
    /// As [`FlatStructuringElement::box_`].
    pub fn cross(radius: &[usize]) -> Result<Self> {
        let width = radius.first().copied().unwrap_or(0);
        Self::build(radius, |step| {
            match step.iter().filter(|&&s| s != 0).count() {
                0 => Some(width),
                1 => Some(0),
                _ => None,
            }
        })
    }

    /// The ellipsoid with semi-axes `radius + 0.5` (ITK's
    /// `FlatStructuringElement::Ball` with its default
    /// `radiusIsParametric = false`).
    ///
    /// # Errors
    ///
    /// As [`FlatStructuringElement::box_`].
    pub fn ball(radius: &[usize]) -> Result<Self> {
        Self::ellipsoid(radius, 0.5)
    }

    /// The ellipsoid with semi-axes exactly `radius` (ITK's
    /// `FlatStructuringElement::Ball` with `radiusIsParametric = true`).
    ///
    /// With a zero radius along one axis this is the flat ellipsoid in the
    /// others; ITK builds only the centre pixel then.
    ///
    /// # Errors
    ///
    /// As [`FlatStructuringElement::box_`].
    pub fn ball_parametric(radius: &[usize]) -> Result<Self> {
        Self::ellipsoid(radius, 0.0)
    }

    fn ellipsoid(radius: &[usize], extra: f64) -> Result<Self> {
        let term = |x: isize, r: usize| {
            if x == 0 {
                0.0
            } else {
                (x as f64 / (r as f64 + extra)).powi(2)
            }
        };
        Self::build(radius, |step| {
            let rest: f64 = (1..radius.len()).map(|a| term(step[a], radius[a])).sum();
            (0..=radius[0])
                .take_while(|&x| term(x as isize, radius[0]) + rest <= 1.0)
                .last()
        })
    }

    /// The radius along each axis.
    #[must_use]
    pub fn radius(&self) -> &[usize] {
        &self.radius
    }

    /// The offsets of the pixels in the element, axis 0 varying fastest.
    #[must_use]
    pub fn offsets(&self) -> Vec<[isize; MAX_DIM]> {
        self.lines
            .iter()
            .flat_map(|line| {
                let w = line.half_width as isize;
                (-w..=w).map(|x| {
                    let mut step = line.step;
                    step[0] = x;
                    step
                })
            })
            .collect()
    }

    pub(crate) fn check_dimension(&self, ndim: usize) -> Result<()> {
        if self.radius.len() == ndim {
            Ok(())
        } else {
            Err(Error::invalid(format!(
                "the structuring element has {} axes and the image {ndim}",
                self.radius.len()
            )))
        }
    }

    /// For each pixel, the best of the values under the element that are inside
    /// the image, where `better(a, b)` says `a` beats `b` and `worst` loses to
    /// everything.
    pub(crate) fn extreme<T: Pixel>(
        &self,
        image: &Image<T>,
        worst: T,
        better: impl Fn(T, T) -> bool + Sync,
    ) -> Result<Vec<T>> {
        let grid = Grid::new(image.geometry());
        self.check_dimension(grid.ndim)?;
        let data = image.data();
        let pick = |a: T, b: T| if better(b, a) { b } else { a };
        let width = grid.size[0];
        let mut out = buffer(grid.len, worst)?;
        let mut run = buffer(grid.len, worst)?;
        let mut widths: Vec<usize> = self.lines.iter().map(|l| l.half_width).collect();
        widths.sort_unstable();
        widths.dedup();
        for w in widths {
            // First the extreme over 2w+1 pixels along axis 0, then the best of
            // those runs at the offsets that have this width.
            for_each_chunk(&mut run, |start, chunk| {
                let mut done = 0;
                while done < chunk.len() {
                    let x = (start + done) % width;
                    let row = start + done - x;
                    let length = (width - x).min(chunk.len() - done);
                    window(
                        &data[row..row + width],
                        w,
                        x,
                        &mut chunk[done..done + length],
                        &pick,
                    );
                    done += length;
                }
            });
            let steps: Vec<[isize; MAX_DIM]> = self
                .lines
                .iter()
                .filter(|l| l.half_width == w)
                .map(|l| l.step)
                .collect();
            for_each_chunk(&mut out, |start, chunk| {
                for (k, value) in chunk.iter_mut().enumerate() {
                    let index = grid.index(start + k);
                    for step in &steps {
                        if let Some(source) = grid.step(&index, step) {
                            *value = pick(*value, run[source]);
                        }
                    }
                }
            });
        }
        Ok(out)
    }
}

/// Sets `out[i]` to the best of `line` within `radius` of `first + i`, by the
/// method of van Herk, Gil, and Werman: prefixes and suffixes of blocks.
fn window<T: Pixel>(
    line: &[T],
    radius: usize,
    first: usize,
    out: &mut [T],
    pick: &impl Fn(T, T) -> T,
) {
    if radius == 0 {
        out.copy_from_slice(&line[first..first + out.len()]);
        return;
    }
    let begin = first.saturating_sub(radius);
    let end = (first + out.len() + radius).min(line.len());
    let source = &line[begin..end];
    let block = 2 * radius + 1;
    let mut forward = source.to_vec();
    for i in 1..forward.len() {
        if !i.is_multiple_of(block) {
            forward[i] = pick(forward[i - 1], forward[i]);
        }
    }
    let mut backward = source.to_vec();
    for i in (1..backward.len()).rev() {
        if !i.is_multiple_of(block) {
            backward[i - 1] = pick(backward[i], backward[i - 1]);
        }
    }
    for (i, value) in out.iter_mut().enumerate() {
        let centre = first - begin + i;
        let low = centre.saturating_sub(radius);
        let high = (centre + radius).min(source.len() - 1);
        *value = if low / block != high / block {
            pick(backward[low], forward[high])
        } else if low.is_multiple_of(block) {
            forward[high]
        } else {
            // Both ends are in one block only where the line ends.
            backward[low]
        };
    }
}
