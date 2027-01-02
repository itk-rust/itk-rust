//! Image filters, named after their [ITK](https://itk.org) counterparts where
//! one exists.
//!
//! Filters never modify their input. Neighbourhood filters repeat the edge
//! pixel past the border (ITK's zero-flux Neumann condition). Many filters use
//! all available processors; their results do not depend on how many.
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
mod grid_common;
mod grid_compose;
mod grid_contour;
mod grid_label;
mod grid_pad;
mod grid_source;
mod grid_transform;
mod intensity;
mod math;
mod math_color;
mod math_compare;
mod math_intensity;
mod math_noise;
mod neighborhood;
mod parallel;
mod smooth;
mod smooth_bilateral;
mod smooth_diffusion;
mod smooth_feature;
mod smooth_gaussian;
mod smooth_hessian;
mod smooth_recursive;
mod smooth_vector;
mod statistics;

pub use geometry::{
    bin_shrink, extract_slice, flip, maximum_intensity_projection, pad, region_of_interest,
    resample, resample_spacing,
};
pub use grid_compose::{
    interleave, interpolate_images, join_series, paste, paste_constant, slice_by_slice, tile,
};
pub use grid_contour::contour_extractor_2d;
pub use grid_label::{
    LABEL_COLORS, binary_contour, change_label, label_contour, label_overlay, label_to_rgb,
};
pub use grid_pad::{mirror_pad, wrap_pad, zero_flux_neumann_pad};
pub use grid_source::{
    GridSource, gabor_image_source, gaussian_image_source, grid_image_source,
    physical_point_image_source,
};
pub use grid_transform::{
    ChangeInformation, change_information, crop, cyclic_shift, expand, flip_image, orient_image,
    permute_axes, shrink, warp,
};
pub use intensity::{
    absolute_difference, add, binary_threshold, clamp, intensity_window, invert, mask, multiply,
    normalize, rescale_intensity, shift_scale, subtract,
};
pub use math::{
    IntegerPixel, RealPixel, abs, acos, and, asin, atan, atan2, binary_magnitude,
    bounded_reciprocal, constrained_value_addition, constrained_value_difference, cos, divide,
    edge_potential, exp, exp_negative, log, log10, maximum, minimum, modulus, nary_add,
    nary_maximum, not, or, pow, rgb_to_luminance, round, sin, sqrt, square, squared_difference,
    tan, ternary_add, ternary_magnitude, ternary_magnitude_squared, vector_magnitude, weighted_add,
    xor,
};
pub use math_color::{Colormap, scalar_to_rgb_colormap};
pub use math_compare::{Staple, checker_board, similarity_index, staple};
pub use math_intensity::{
    histogram_matching, mask_negated, mask_with_value, normalize_to_constant, sigmoid,
};
pub use math_noise::{additive_gaussian_noise, salt_and_pepper_noise, shot_noise, speckle_noise};
pub use neighborhood::{gaussian, gradient, gradient_magnitude, laplacian, mean, median};
// For the sibling crates; not part of the interface.
#[doc(hidden)]
pub use parallel::for_each_chunk;
pub use smooth_bilateral::bilateral;
pub use smooth_diffusion::{
    AnisotropicDiffusion, binary_min_max_curvature_flow, curvature_anisotropic_diffusion,
    curvature_flow, gradient_anisotropic_diffusion, min_max_curvature_flow,
};
pub use smooth_feature::{
    CannyOptions, canny_edge_detection, derivative, laplacian_sharpening, neighborhood_operator,
    noise, simple_contour_extractor, sobel_edge_detection, unsharp_mask, zero_crossing,
    zero_crossing_based_edge_detection,
};
pub use smooth_gaussian::{
    DiscreteGaussianOptions, binomial_blur, derivative_operator, discrete_gaussian,
    discrete_gaussian_derivative, gaussian_operator,
};
pub use smooth_hessian::{
    MultiScaleMeasure, Objectness, SigmaStepMethod, SigmaSteps, hessian_3d_to_vesselness_measure,
    hessian_to_objectness_measure, multi_scale_hessian_based_measure,
};
pub use smooth_recursive::{
    GaussianOrder, gradient_magnitude_recursive_gaussian, gradient_recursive_gaussian,
    hessian_recursive_gaussian, laplacian_recursive_gaussian, recursive_gaussian,
    smoothing_recursive_gaussian,
};
pub use smooth_vector::{
    difference_of_gaussians_gradient, gradient_vector_flow, vector_gradient_anisotropic_diffusion,
    vector_gradient_magnitude,
};
pub use statistics::{Statistics, histogram, label_statistics, statistics};
