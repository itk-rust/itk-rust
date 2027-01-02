//! Grayscale morphology with flat structuring elements.
//!
//! All of these refuse images that contain NaN.

use itk_core::{Geometry, Image, MAX_DIM, Pixel, Result};

use crate::morphology_grid::{Grid, buffer, check_ordered, highest, lowest};
use crate::morphology_kernel::FlatStructuringElement;

/// The maximum under the element at each pixel (ITK's
/// `GrayscaleDilateImageFilter`). Pixels outside the image are ignored.
///
/// # Errors
///
/// If the element's number of axes differs from the image's, the image
/// contains NaN, or memory runs out.
pub fn grayscale_dilate<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
) -> Result<Image<T>> {
    check_ordered(image)?;
    let data = kernel.extreme(image, lowest::<T>(), |a, b| a > b)?;
    Image::new(image.geometry().clone(), data)
}

/// The minimum under the element at each pixel (ITK's
/// `GrayscaleErodeImageFilter`). Pixels outside the image are ignored.
///
/// # Errors
///
/// As [`grayscale_dilate`].
pub fn grayscale_erode<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
) -> Result<Image<T>> {
    check_ordered(image)?;
    let data = kernel.extreme(image, highest::<T>(), |a, b| a < b)?;
    Image::new(image.geometry().clone(), data)
}

/// The image surrounded by `margin` pixels of `value` on each side. Only the
/// pixel grid is meaningful: spacing, origin, and direction are not kept.
pub(crate) fn padded<T: Pixel>(image: &Image<T>, margin: &[usize], value: T) -> Result<Image<T>> {
    let grid = Grid::new(image.geometry());
    let size: Vec<usize> = (0..grid.ndim)
        .map(|a| grid.size[a].saturating_add(2 * margin[a]))
        .collect();
    let geometry = Geometry::new(&size)?;
    let mut data = buffer(geometry.len(), value)?;
    for (row, source) in image.data().chunks_exact(grid.size[0]).enumerate() {
        let start = shifted(&geometry, grid.index(row * grid.size[0]), margin);
        data[start..start + source.len()].copy_from_slice(source);
    }
    Image::new(geometry, data)
}

/// The offset in a padded grid of the pixel at `index` of the original.
fn shifted(padded: &Geometry, mut index: [usize; MAX_DIM], margin: &[usize]) -> usize {
    for (i, m) in index.iter_mut().zip(margin) {
        *i += m;
    }
    let strides = padded.strides();
    index.iter().zip(strides).map(|(i, s)| i * s).sum()
}

/// Undoes [`padded`], putting the pixels back on the original grid.
pub(crate) fn cropped<T: Pixel>(
    image: &Image<T>,
    margin: &[usize],
    original: &Geometry,
) -> Result<Image<T>> {
    let grid = Grid::new(original);
    let mut data = buffer(grid.len, T::default())?;
    for (row, target) in data.chunks_exact_mut(grid.size[0]).enumerate() {
        let start = shifted(image.geometry(), grid.index(row * grid.size[0]), margin);
        target.copy_from_slice(&image.data()[start..start + target.len()]);
    }
    Image::new(original.clone(), data)
}

/// Erosion then dilation, removing bright detail smaller than the element (ITK's
/// `GrayscaleMorphologicalOpeningImageFilter` with its default
/// `SafeBorder`: the image is padded first, so the border does not cut objects).
///
/// # Errors
///
/// As [`grayscale_dilate`].
pub fn grayscale_morphological_opening<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
) -> Result<Image<T>> {
    kernel.check_dimension(image.geometry().ndim())?;
    let margin = kernel.radius();
    let wide = padded(image, margin, highest::<T>())?;
    let opened = grayscale_dilate(&grayscale_erode(&wide, kernel)?, kernel)?;
    cropped(&opened, margin, image.geometry())
}

/// Dilation then erosion, filling dark detail smaller than the element (ITK's
/// `GrayscaleMorphologicalClosingImageFilter` with its default `SafeBorder`).
///
/// # Errors
///
/// As [`grayscale_dilate`].
pub fn grayscale_morphological_closing<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
) -> Result<Image<T>> {
    kernel.check_dimension(image.geometry().ndim())?;
    let margin = kernel.radius();
    let wide = padded(image, margin, lowest::<T>())?;
    let closed = grayscale_erode(&grayscale_dilate(&wide, kernel)?, kernel)?;
    cropped(&closed, margin, image.geometry())
}

/// `a - b` pixel by pixel, saturating in the pixel type.
pub(crate) fn difference<T: Pixel>(a: &Image<T>, b: &Image<T>) -> Result<Image<T>> {
    a.zip_map(b, |x, y| {
        // Equal infinities differ by nothing.
        if x == y {
            T::default()
        } else {
            T::from_f64(x.to_f64() - y.to_f64())
        }
    })
}

/// The dilation minus the erosion (ITK's `MorphologicalGradientImageFilter`).
///
/// A difference too large for the pixel type saturates, where ITK wraps around;
/// this can only happen for signed integer types.
///
/// # Errors
///
/// As [`grayscale_dilate`].
pub fn morphological_gradient<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
) -> Result<Image<T>> {
    difference(
        &grayscale_dilate(image, kernel)?,
        &grayscale_erode(image, kernel)?,
    )
}

/// The image minus its opening: small bright detail (ITK's
/// `WhiteTopHatImageFilter`). Saturates as [`morphological_gradient`] does.
///
/// # Errors
///
/// As [`grayscale_dilate`].
pub fn white_top_hat<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
) -> Result<Image<T>> {
    difference(image, &grayscale_morphological_opening(image, kernel)?)
}

/// The closing of the image minus the image: small dark detail (ITK's
/// `BlackTopHatImageFilter`). Saturates as [`morphological_gradient`] does.
///
/// # Errors
///
/// As [`grayscale_dilate`].
pub fn black_top_hat<T: Pixel>(
    image: &Image<T>,
    kernel: &FlatStructuringElement,
) -> Result<Image<T>> {
    difference(&grayscale_morphological_closing(image, kernel)?, image)
}
