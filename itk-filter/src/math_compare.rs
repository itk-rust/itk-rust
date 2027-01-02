//! Comparing images: checkerboards, overlap, and STAPLE, after ITK's `ITKImageCompare` module.

use itk_core::{Error, Image, Pixel, Result};

use crate::math::{RealPixel, check_grid};

/// Blocks of `a` and `b` in turn (`CheckerBoardImageFilter`). `pattern` counts
/// the blocks along each axis; ITK's default is 4. A block is
/// `size / count` pixels, rounded down, so an axis whose size is not a
/// multiple of its count ends with further, narrower blocks. The first block is
/// from `a`.
///
/// # Errors
///
/// If the images do not occupy the same grid, `pattern` does not have one count
/// per axis, or a count is zero or exceeds the axis size (where ITK divides by
/// zero).
pub fn checker_board<T: Pixel>(a: &Image<T>, b: &Image<T>, pattern: &[usize]) -> Result<Image<T>> {
    check_grid(a, b)?;
    let geometry = a.geometry();
    let size = geometry.size();
    if pattern.len() != size.len() || pattern.iter().zip(size).any(|(&p, &s)| p == 0 || p > s) {
        return Err(Error::invalid(format!(
            "checker pattern {pattern:?} does not suit size {size:?}"
        )));
    }
    let other = b.data();
    Ok(crate::math::map_at(a, |offset, v| {
        let index = geometry.index_of(offset);
        let blocks: usize = index
            .iter()
            .zip(size.iter().zip(pattern))
            .map(|(&i, (&s, &p))| i / (s / p))
            .sum();
        if blocks % 2 == 0 { v } else { other[offset] }
    }))
}

/// The Dice overlap of the non-zero pixels of two images,
/// `2 |A and B| / (|A| + |B|)` (`SimilarityIndexImageFilter`). Two empty images
/// give 0, as in ITK.
///
/// # Errors
///
/// If the images do not occupy the same grid.
pub fn similarity_index<T: Pixel, U: Pixel>(a: &Image<T>, b: &Image<U>) -> Result<f64> {
    check_grid(a, b)?;
    let (mut first, mut second, mut both) = (0u64, 0u64, 0u64);
    for (x, y) in a.data().iter().zip(b.data()) {
        let (x, y) = (x.to_f64() != 0.0, y.to_f64() != 0.0);
        first += u64::from(x);
        second += u64::from(y);
        both += u64::from(x && y);
    }
    Ok(if first + second == 0 {
        0.0
    } else {
        2.0 * both as f64 / (first + second) as f64
    })
}

/// What [`staple`] estimates.
#[derive(Clone, Debug, PartialEq)]
pub struct Staple<U: Pixel> {
    /// The probability, at each pixel, that it belongs to the true segmentation.
    pub probability: Image<U>,
    /// For each input, the fraction of the true foreground it marks.
    pub sensitivity: Vec<f64>,
    /// For each input, the fraction of the true background it leaves unmarked.
    pub specificity: Vec<f64>,
    /// The number of iterations before convergence, counted as ITK counts them:
    /// the one that finds no change is not included.
    pub iterations: usize,
}

/// Simultaneous truth and performance level estimation (`STAPLEImageFilter`),
/// after Warfield, Zou, and Wells (2004): from several binary segmentations of
/// one image, estimates the hidden true segmentation and how well each
/// performed, by expectation maximisation.
///
/// A pixel is marked where it equals `foreground`. The prior probability of
/// foreground is the fraction of marks over all inputs times
/// `confidence_weight` (ITK's default is 1). Iteration stops when no
/// sensitivity or specificity moves by 1e-7 or more, or after
/// `maximum_iterations`.
///
/// # Errors
///
/// If there are no inputs, they do not occupy the same grid,
/// `maximum_iterations` is zero, the prior is not in `0..=1`, or the estimate is
/// undefined: nothing or everything is foreground. ITK returns NaN there.
pub fn staple<T: Pixel, U: RealPixel>(
    segmentations: &[&Image<T>],
    foreground: T,
    maximum_iterations: usize,
    confidence_weight: f64,
) -> Result<Staple<U>> {
    let Some((first, rest)) = segmentations.split_first() else {
        return Err(Error::invalid("STAPLE needs at least one segmentation"));
    };
    for image in rest {
        check_grid(first, image)?;
    }
    if maximum_iterations == 0 {
        return Err(Error::invalid("STAPLE needs at least one iteration"));
    }
    let raters = segmentations.len();
    let pixels = first.data().len();
    let marked = |j: usize, i: usize| segmentations[j].data()[i] == foreground;

    let mut probability = first.map(|_| U::default());
    let mut total = 0.0;
    for (i, w) in probability.data_mut().iter_mut().enumerate() {
        let votes = (0..raters).filter(|&j| marked(j, i)).count();
        *w = U::from_f64(votes as f64 / raters as f64);
        total += w.to_f64();
    }
    let prior = total / pixels as f64 * confidence_weight;
    if !(0.0..=1.0).contains(&prior) {
        return Err(Error::invalid(format!(
            "STAPLE prior {prior} is not a probability"
        )));
    }

    let mut sensitivity = vec![f64::NAN; raters];
    let mut specificity = vec![f64::NAN; raters];
    let mut iterations = maximum_iterations;
    for iteration in 0..maximum_iterations {
        let mut converged = true;
        for j in 0..raters {
            let (mut hit, mut inside, mut pass, mut outside) = (0.0, 0.0, 0.0, 0.0);
            for (i, w) in probability.data().iter().enumerate() {
                let w = w.to_f64();
                inside += w;
                outside += 1.0 - w;
                if marked(j, i) {
                    hit += w;
                } else {
                    pass += 1.0 - w;
                }
            }
            if !(inside > 0.0 && outside > 0.0) {
                return Err(Error::invalid(
                    "STAPLE is undefined when nothing or everything is foreground",
                ));
            }
            let (p, q) = (hit / inside, pass / outside);
            converged &= (p - sensitivity[j]).abs() < 1e-7 && (q - specificity[j]).abs() < 1e-7;
            (sensitivity[j], specificity[j]) = (p, q);
        }
        for (i, w) in probability.data_mut().iter_mut().enumerate() {
            let (mut yes, mut no) = (prior, 1.0 - prior);
            for j in 0..raters {
                if marked(j, i) {
                    yes *= sensitivity[j];
                    no *= 1.0 - specificity[j];
                } else {
                    yes *= 1.0 - sensitivity[j];
                    no *= specificity[j];
                }
            }
            if yes + no <= 0.0 {
                return Err(Error::invalid(
                    "STAPLE cannot weigh a pixel: both outcomes have probability zero",
                ));
            }
            *w = U::from_f64(yes / (yes + no));
        }
        if converged {
            iterations = iteration;
            break;
        }
    }
    Ok(Staple {
        probability,
        sensitivity,
        specificity,
        iterations,
    })
}
