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
mod distance_chamfer;
mod distance_convolution;
mod distance_fft;
mod distance_label;
mod distance_label_ops;
mod distance_lines;
mod distance_map;
mod distance_march;
mod distance_surface;
mod morphology;
mod morphology_binary;
mod morphology_grayscale;
mod morphology_grid;
mod morphology_kernel;
mod morphology_labels;
mod morphology_reconstruction;
mod morphology_region_growing;
mod morphology_watershed;
mod overlap;
mod threshold;
mod threshold_histogram;
mod threshold_methods;

pub use components::{Components, Connectivity, connected_components, connected_threshold};
pub use distance_chamfer::{
    approximate_signed_distance_map, fast_chamfer_distance, iso_contour_distance,
};
pub use distance_convolution::{
    ConvolutionOptions, CorrelationOptions, DeconvolutionOptions, convolution, fft_convolution,
    fft_normalized_correlation, inverse_deconvolution, landweber_deconvolution,
    masked_fft_normalized_correlation, projected_landweber_deconvolution,
    richardson_lucy_deconvolution, tikhonov_deconvolution, wiener_deconvolution,
};
pub use distance_fft::{
    Boundary, ComplexImage, complex_to_complex_fft, complex_to_complex_fft_1d, fft_pad, fft_shift,
    forward_fft, forward_fft_1d, full_to_half_hermitian, half_hermitian_to_real_inverse_fft,
    half_to_full_hermitian, inverse_fft, inverse_fft_1d, real_to_half_hermitian_forward_fft,
};
pub use distance_label::{
    IntensityStatistics, LabelStatisticsOptions, ObjectStatistics, ShapeStatistics,
    label_intensity_statistics, label_shape_statistics,
};
pub use distance_label_ops::{
    BinaryOptions, ShapeAttribute, StatisticsAttribute, aggregate_labels, auto_crop_labels,
    binary_grind_peak, binary_not, binary_reconstruction_by_dilation,
    binary_reconstruction_by_erosion, binary_shape_keep_n_objects, binary_shape_opening,
    binary_statistics_keep_n_objects, binary_statistics_opening, change_labels, label_map_mask,
    label_shape_keep_n_objects, label_shape_opening, label_statistics_keep_n_objects,
    label_statistics_opening, relabel_labels, shape_relabel, statistics_relabel,
};
pub use distance_map::{
    DanielssonDistanceMap, DistanceMapOptions, danielsson_distance_map,
    signed_danielsson_distance_map, signed_maurer_distance_map,
};
pub use distance_march::{
    FastMarchingOptions, Seed, UNREACHED, fast_marching, fast_marching_extension,
    fast_marching_upwind_gradient,
};
pub use distance_surface::{
    Hausdorff, contour_directed_mean_distance, contour_mean_distance, directed_hausdorff_distance,
    hausdorff_distance,
};
pub use morphology::{Shape, closing, dilate, erode, fill_holes, opening};
pub use morphology_binary::{
    binary_closing_by_reconstruction, binary_dilate, binary_erode, binary_morphological_closing,
    binary_morphological_opening, binary_opening_by_reconstruction, binary_pruning,
    binary_thinning,
};
pub use morphology_grayscale::{
    black_top_hat, grayscale_dilate, grayscale_erode, grayscale_morphological_closing,
    grayscale_morphological_opening, morphological_gradient, white_top_hat,
};
pub use morphology_kernel::FlatStructuringElement;
pub use morphology_labels::{connected_component, relabel_component, scalar_connected_component};
pub use morphology_reconstruction::{
    closing_by_reconstruction, double_threshold, grayscale_connected_closing,
    grayscale_connected_opening, grayscale_fillhole, grayscale_geodesic_dilate,
    grayscale_geodesic_erode, grayscale_grind_peak, h_concave, h_convex, h_maxima, h_minima,
    opening_by_reconstruction, reconstruction_by_dilation, reconstruction_by_erosion,
    regional_maxima, regional_minima, valued_regional_maxima, valued_regional_minima,
};
pub use morphology_region_growing::{
    ConfidenceConnected, ConfidenceRegion, IsolatedConnected, IsolatedRegion, confidence_connected,
    isolated_connected, neighborhood_connected,
};
pub use morphology_watershed::{morphological_watershed, morphological_watershed_from_markers};
pub use overlap::{Overlap, label_overlap};
pub use threshold::{otsu, otsu_threshold};
pub use threshold_histogram::Histogram;
pub use threshold_methods::{HistogramThresholdOptions, ThresholdMethod, histogram_threshold};
