//! Shared helpers of the distance, transform, and convolution modules.

use itk_core::{Error, Geometry, MAX_DIM, Result};
use itk_filter::for_each_chunk;

/// Longest line that is shared out between processors; a longer one would be
/// recomputed for every chunk it crosses.
const LINE: usize = 1 << 12;

/// Replaces every line of `data` along `axis` by `work(line, new_line)`.
pub(crate) fn map_lines<T: Copy + Default + Send + Sync>(
    data: &mut [T],
    size: [usize; MAX_DIM],
    axis: usize,
    work: impl Fn(&[T], &mut [T]) + Sync,
) {
    let n = size[axis];
    let stride: usize = size[..axis].iter().product();
    let base = |line: usize| line / stride * stride * n + line % stride;
    let mut lines = vec![T::default(); data.len()];
    let source: &[T] = data;
    let run = |start: usize, chunk: &mut [T]| {
        let mut input = vec![T::default(); n];
        let mut output = vec![T::default(); n];
        let mut done = 0;
        while done < chunk.len() {
            let position = start + done;
            let first = base(position / n);
            for (i, v) in input.iter_mut().enumerate() {
                *v = source[first + i * stride];
            }
            work(&input, &mut output);
            let skip = position % n;
            let take = (n - skip).min(chunk.len() - done);
            chunk[done..done + take].copy_from_slice(&output[skip..skip + take]);
            done += take;
        }
    };
    if n <= LINE {
        for_each_chunk(&mut lines, run);
    } else {
        run(0, &mut lines);
    }
    for (k, line) in lines.chunks_exact(n).enumerate() {
        let first = base(k);
        for (i, &v) in line.iter().enumerate() {
            data[first + i * stride] = v;
        }
    }
}

/// The offsets of a neighbourhood of radius one, without the centre, keeping
/// those that move along at most `moves` axes.
pub(crate) fn neighborhood(ndim: usize, moves: usize) -> Vec<[isize; MAX_DIM]> {
    (0..3usize.pow(ndim as u32))
        .map(|mut k| {
            let mut step = [0isize; MAX_DIM];
            for s in step.iter_mut().take(ndim) {
                *s = (k % 3) as isize - 1;
                k /= 3;
            }
            step
        })
        .filter(|s| (1..=moves).contains(&s.iter().filter(|&&v| v != 0).count()))
        .collect()
}

/// The buffer position one step from `index`, if it is inside the image.
pub(crate) fn step_from(
    index: &[usize; MAX_DIM],
    step: &[isize; MAX_DIM],
    size: &[usize; MAX_DIM],
    strides: &[usize; MAX_DIM],
) -> Option<usize> {
    let mut offset = 0;
    for a in 0..MAX_DIM {
        match index[a].checked_add_signed(step[a]) {
            Some(i) if i < size[a] => offset += i * strides[a],
            _ => return None,
        }
    }
    Some(offset)
}

/// Spacing for a distance computation: the image's, or one per axis.
///
/// Distances are measured along the index axes, so with spacing the axes must
/// be perpendicular unit vectors.
pub(crate) fn distance_spacing(
    geometry: &Geometry,
    use_image_spacing: bool,
) -> Result<[f64; MAX_DIM]> {
    let mut spacing = [1.0; MAX_DIM];
    if use_image_spacing {
        let n = geometry.ndim();
        for a in 0..n {
            for b in 0..=a {
                let dot: f64 = (0..n)
                    .map(|r| geometry.direction_at(r, a) * geometry.direction_at(r, b))
                    .sum();
                let want = if a == b { 1.0 } else { 0.0 };
                if (dot - want).abs() > 1e-3 {
                    return Err(Error::unsupported(
                        "distances need perpendicular unit axes; resample the image first",
                    ));
                }
            }
        }
        spacing[..n].copy_from_slice(geometry.spacing());
        if !spacing.iter().all(|s| (1e-100..1e100).contains(s)) {
            return Err(Error::invalid("spacing is too extreme to square"));
        }
    }
    Ok(spacing)
}
