//! Iso-contours of 2D images, as ITK's `ContourExtractor2DImageFilter` traces
//! them.

use std::collections::{HashMap, VecDeque};

use itk_core::{Error, Image, Pixel, Result};

use crate::grid_common::check_output;

/// A point as a continuous index.
type Vertex = [f64; 2];

/// One contour: its vertices in order. A closed contour ends where it starts.
type Contour = VecDeque<Vertex>;

#[derive(Default)]
struct Tracer {
    /// Contours in the order they were begun; `None` once joined to another.
    contours: Vec<Option<Contour>>,
    /// The open contour that starts, or ends, at each point. Where contours
    /// meet at a point, the first to get there keeps the entry, as in ITK.
    starts: HashMap<[u64; 2], usize>,
    ends: HashMap<[u64; 2], usize>,
}

/// Points are shared exactly: a crossing is computed the same way from either
/// of the two squares that meet there.
fn key(v: Vertex) -> [u64; 2] {
    v.map(f64::to_bits)
}

impl Tracer {
    /// Adds the directed segment from `a` to `b`, joining it to what it touches.
    fn add(&mut self, a: Vertex, b: Vertex) {
        if key(a) == key(b) {
            return;
        }
        let head = self.ends.remove(&key(a));
        let tail = self.starts.remove(&key(b));
        match (head, tail) {
            (Some(head), Some(tail)) if head == tail => {
                if let Some(c) = &mut self.contours[head] {
                    c.push_back(b);
                }
            }
            (Some(head), Some(tail)) => self.join(head, tail),
            (Some(head), None) => {
                if let Some(c) = &mut self.contours[head] {
                    c.push_back(b);
                    self.ends.entry(key(b)).or_insert(head);
                }
            }
            (None, Some(tail)) => {
                if let Some(c) = &mut self.contours[tail] {
                    c.push_front(a);
                    self.starts.entry(key(a)).or_insert(tail);
                }
            }
            (None, None) => {
                let id = self.contours.len();
                self.starts.entry(key(a)).or_insert(id);
                self.ends.entry(key(b)).or_insert(id);
                self.contours.push(Some(VecDeque::from([a, b])));
            }
        }
    }

    /// Appends contour `tail` to contour `head`, keeping the older place in the
    /// list.
    fn join(&mut self, head: usize, tail: usize) {
        let (Some(mut first), Some(mut second)) =
            (self.contours[head].take(), self.contours[tail].take())
        else {
            return;
        };
        // Move the shorter into the longer.
        let joined = if first.len() >= second.len() {
            first.append(&mut second);
            first
        } else {
            while let Some(v) = first.pop_back() {
                second.push_front(v);
            }
            second
        };
        // Only the end of the kept contour that moved needs a new entry.
        let keep = head.min(tail);
        if keep == head {
            if let Some(&b) = joined.back() {
                self.ends.insert(key(b), keep);
            }
        } else if let Some(&a) = joined.front() {
            self.starts.insert(key(a), keep);
        }
        self.contours[keep] = Some(joined);
    }
}

/// Traces the lines where a 2D image crosses `contour_value`, by marching
/// squares, as ITK's `ContourExtractor2DImageFilter` does.
///
/// Each contour is a list of continuous indices `[x, y]`, placed by linear
/// interpolation between pixels above the value and pixels at or below it. A
/// closed contour repeats its first vertex at the end; one that leaves the image
/// is open. Higher values lie to one side, the same for all contours;
/// `reverse_contour_orientation` runs every contour the other way. Where two
/// high pixels touch only at a corner, `vertex_connect_high_pixels` joins them,
/// and otherwise the low pair.
///
/// ITK returns path objects rather than lists, and can also trace label images.
///
/// # Errors
///
/// If the image is not 2D, has more than 2^31 pixels, a pixel is not finite, or
/// `contour_value` is not finite.
pub fn contour_extractor_2d<T: Pixel>(
    image: &Image<T>,
    contour_value: f64,
    reverse_contour_orientation: bool,
    vertex_connect_high_pixels: bool,
) -> Result<Vec<Vec<[f64; 2]>>> {
    let g = image.geometry();
    if g.ndim() != 2 {
        return Err(Error::invalid("contours are traced in 2D images"));
    }
    check_output(g.size())?;
    if !contour_value.is_finite() || image.data().iter().any(|v| !v.to_f64().is_finite()) {
        return Err(Error::invalid("contours need finite values"));
    }
    let (width, height) = (g.size()[0], g.size()[1]);
    let data = image.data();
    let mut tracer = Tracer::default();
    for y in 0..height.saturating_sub(1) {
        for x in 0..width - 1 {
            let at = |dx: usize, dy: usize| data[x + dx + width * (y + dy)].to_f64();
            let (v00, v10, v01, v11) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
            let case = [v00, v10, v01, v11]
                .iter()
                .enumerate()
                .fold(0, |case, (k, &v)| case | u8::from(v > contour_value) << k);
            if case == 0 || case == 15 {
                continue;
            }
            // Where each side of the square is crossed. Only the sides that a
            // case names are, so no division by zero is ever used.
            let cross = |a: f64, b: f64| (contour_value - a) / (b - a);
            let (fx, fy) = (x as f64, y as f64);
            let top = [fx + cross(v00, v10), fy];
            let bottom = [fx + cross(v01, v11), fy + 1.0];
            let left = [fx, fy + cross(v00, v01)];
            let right = [fx + 1.0, fy + cross(v10, v11)];
            // Bits: 1 is (x, y), 2 is (x+1, y), 4 is (x, y+1), 8 is (x+1, y+1).
            let segments: [Option<(Vertex, Vertex)>; 2] = match case {
                1 => [Some((top, left)), None],
                2 => [Some((right, top)), None],
                3 => [Some((right, left)), None],
                4 => [Some((left, bottom)), None],
                5 => [Some((top, bottom)), None],
                6 if vertex_connect_high_pixels => [Some((left, top)), Some((right, bottom))],
                6 => [Some((right, top)), Some((left, bottom))],
                7 => [Some((right, bottom)), None],
                8 => [Some((bottom, right)), None],
                9 if vertex_connect_high_pixels => [Some((top, right)), Some((bottom, left))],
                9 => [Some((top, left)), Some((bottom, right))],
                10 => [Some((bottom, top)), None],
                11 => [Some((bottom, left)), None],
                12 => [Some((left, right)), None],
                13 => [Some((top, right)), None],
                _ => [Some((left, top)), None],
            };
            for (a, b) in segments.into_iter().flatten() {
                tracer.add(a, b);
            }
        }
    }
    Ok(tracer
        .contours
        .into_iter()
        .flatten()
        .map(|c| {
            let mut c = Vec::from(c);
            if reverse_contour_orientation {
                c.reverse();
            }
            c
        })
        .collect())
}
