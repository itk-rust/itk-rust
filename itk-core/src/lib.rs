//! Core types for ITK for Rust: N-dimensional images with physical geometry,
//! pixel types, interpolation, and linear transforms.
//!
//! The model follows the [Insight Toolkit (ITK)](https://itk.org): an image is
//! a grid of pixels placed in physical space by an origin, a spacing, and a
//! direction matrix, in millimetres, in the LPS (left, posterior, superior)
//! patient coordinate system. Index 0 varies fastest.
//!
//! ```
//! use itk_core::{Geometry, Image};
//!
//! let geometry = Geometry::new(&[4, 3])?.with_spacing(&[0.5, 2.0])?;
//! let image = Image::from_fn(geometry, |index| (index[0] + 10 * index[1]) as u16)?;
//! assert_eq!(image.get(&[1, 2]), Some(21));
//! assert_eq!(image.geometry().index_to_point(&[1.0, 2.0])[..2], [0.5, 4.0]);
//! # Ok::<(), itk_core::Error>(())
//! ```

mod any;
mod error;
mod geometry;
mod image;
pub mod interpolate;
mod pixel;
pub mod registration_field;
pub mod registration_interpolate;
pub mod registration_transform;
pub mod transform;

pub use any::AnyImage;
pub use error::{Error, Result};
pub use geometry::{Geometry, MAX_DIM, Point};
pub use image::Image;
pub use pixel::{Pixel, PixelType};
