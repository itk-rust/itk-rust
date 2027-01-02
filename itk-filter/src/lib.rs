//! Image filters, named after their [ITK](https://itk.org) counterparts where
//! one exists.
//!
//! Filters never modify their input. Neighbourhood filters repeat the edge
//! pixel past the border (ITK's zero-flux Neumann condition). The median uses
//! all available processors; its result does not depend on how many.
//!
//! ```
//! use itk_core::{Geometry, Image};
//!
//! let image = Image::from_fn(Geometry::new(&[8, 8])?, |i| i[0] as i16)?;
//! let smooth = itk_filter::gaussian(&image, 1.0)?;
//! let stats = itk_filter::statistics(&smooth);
//! assert!(stats.max <= 7.0);
//! # Ok::<(), itk_core::Error>(())
//! ```

mod geometry;
mod intensity;
mod neighborhood;
mod parallel;
mod statistics;

pub use geometry::{
    bin_shrink, extract_slice, flip, maximum_intensity_projection, pad, region_of_interest,
    resample, resample_spacing,
};
pub use intensity::{
    absolute_difference, add, binary_threshold, clamp, intensity_window, invert, mask, multiply,
    normalize, rescale_intensity, shift_scale, subtract,
};
pub use neighborhood::{gaussian, gradient, gradient_magnitude, laplacian, mean, median};
// For the sibling crates; not part of the interface.
#[doc(hidden)]
pub use parallel::for_each_chunk;
pub use statistics::{Statistics, histogram, label_statistics, statistics};
