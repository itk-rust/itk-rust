//! Segmentation: thresholding, connected components, region growing, binary
//! morphology, and overlap measures.
//!
//! Masks are `u8` images in which any non-zero pixel is foreground.
//!
//! ```
//! use itk_core::{Geometry, Image};
//!
//! let image = Image::from_fn(Geometry::new(&[10, 10])?, |i| if i[0] > 4 { 200u8 } else { 10 })?;
//! let mask = itk_segmentation::otsu(&image, 256)?.0;
//! let components = itk_segmentation::connected_components(&mask, Default::default())?;
//! assert_eq!(components.count, 1);
//! # Ok::<(), itk_core::Error>(())
//! ```

mod components;
mod morphology;
mod overlap;
mod threshold;

pub use components::{Components, Connectivity, connected_components, connected_threshold};
pub use morphology::{Shape, closing, dilate, erode, fill_holes, opening};
pub use overlap::{Overlap, label_overlap};
pub use threshold::{otsu, otsu_threshold};
