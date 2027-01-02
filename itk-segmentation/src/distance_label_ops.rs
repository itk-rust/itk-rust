//! Keeping, removing, and renumbering the objects of label and binary images
//! (ITK module `ITKLabelMap`).
//!
//! As in [`crate::label_shape_statistics`], a label image stands for ITK's
//! `LabelMap`, and zero is its background. ITK's label and reconstruction
//! filters default to the lowest value of the pixel type as background, which is
//! zero only for unsigned types.

use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;

use itk_core::{Error, Image, Pixel, Result};

use crate::distance_label::labels_of;
use crate::distance_lines::{neighborhood, step_from};
use crate::{
    Connectivity, LabelStatisticsOptions, ShapeStatistics, connected_components,
    label_intensity_statistics, label_shape_statistics,
};

/// A scalar property of an object, named as ITK names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeAttribute {
    /// The label itself.
    Label,
    /// ITK's default for the shape filters.
    NumberOfPixels,
    /// See [`ShapeStatistics::physical_size`].
    PhysicalSize,
    /// See [`ShapeStatistics::number_of_pixels_on_border`].
    NumberOfPixelsOnBorder,
    /// See [`ShapeStatistics::perimeter_on_border`].
    PerimeterOnBorder,
    /// See [`ShapeStatistics::feret_diameter`].
    FeretDiameter,
    /// See [`ShapeStatistics::elongation`].
    Elongation,
    /// See [`ShapeStatistics::perimeter`].
    Perimeter,
    /// See [`ShapeStatistics::roundness`].
    Roundness,
    /// See [`ShapeStatistics::equivalent_spherical_radius`].
    EquivalentSphericalRadius,
    /// See [`ShapeStatistics::equivalent_spherical_perimeter`].
    EquivalentSphericalPerimeter,
    /// See [`ShapeStatistics::flatness`].
    Flatness,
    /// See [`ShapeStatistics::perimeter_on_border_ratio`].
    PerimeterOnBorderRatio,
}

/// A scalar property of an object's values in a feature image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatisticsAttribute {
    /// A property of the shape.
    Shape(ShapeAttribute),
    /// The smallest value.
    Minimum,
    /// The largest value.
    Maximum,
    /// ITK's default for the statistics filters.
    Mean,
    /// The sum of the values.
    Sum,
    /// The standard deviation.
    StandardDeviation,
    /// The variance.
    Variance,
    /// The median.
    Median,
    /// The kurtosis.
    Kurtosis,
    /// The skewness.
    Skewness,
    /// The weighted elongation.
    WeightedElongation,
    /// The weighted flatness.
    WeightedFlatness,
}

const SHAPE_NAMES: [(&str, ShapeAttribute); 13] = [
    ("Label", ShapeAttribute::Label),
    ("NumberOfPixels", ShapeAttribute::NumberOfPixels),
    ("PhysicalSize", ShapeAttribute::PhysicalSize),
    (
        "NumberOfPixelsOnBorder",
        ShapeAttribute::NumberOfPixelsOnBorder,
    ),
    ("PerimeterOnBorder", ShapeAttribute::PerimeterOnBorder),
    ("FeretDiameter", ShapeAttribute::FeretDiameter),
    ("Elongation", ShapeAttribute::Elongation),
    ("Perimeter", ShapeAttribute::Perimeter),
    ("Roundness", ShapeAttribute::Roundness),
    (
        "EquivalentSphericalRadius",
        ShapeAttribute::EquivalentSphericalRadius,
    ),
    (
        "EquivalentSphericalPerimeter",
        ShapeAttribute::EquivalentSphericalPerimeter,
    ),
    ("Flatness", ShapeAttribute::Flatness),
    (
        "PerimeterOnBorderRatio",
        ShapeAttribute::PerimeterOnBorderRatio,
    ),
];

impl FromStr for ShapeAttribute {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self> {
        SHAPE_NAMES
            .iter()
            .find(|(n, _)| *n == name)
            .map(|&(_, a)| a)
            .ok_or_else(|| Error::invalid(format!("unknown shape attribute {name:?}")))
    }
}

impl FromStr for StatisticsAttribute {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self> {
        Ok(match name {
            "Minimum" => Self::Minimum,
            "Maximum" => Self::Maximum,
            "Mean" => Self::Mean,
            "Sum" => Self::Sum,
            "StandardDeviation" => Self::StandardDeviation,
            "Variance" => Self::Variance,
            "Median" => Self::Median,
            "Kurtosis" => Self::Kurtosis,
            "Skewness" => Self::Skewness,
            "WeightedElongation" => Self::WeightedElongation,
            "WeightedFlatness" => Self::WeightedFlatness,
            _ => Self::Shape(name.parse()?),
        })
    }
}

impl ShapeAttribute {
    fn options(self) -> LabelStatisticsOptions {
        LabelStatisticsOptions {
            compute_feret_diameter: self == Self::FeretDiameter,
            bins: None,
        }
    }

    fn value(self, label: i64, s: &ShapeStatistics) -> Result<f64> {
        let estimated = |v: Option<f64>| {
            v.ok_or_else(|| Error::unsupported("the perimeter is estimated in 2D and 3D only"))
        };
        Ok(match self {
            Self::Label => label as f64,
            Self::NumberOfPixels => s.number_of_pixels as f64,
            Self::PhysicalSize => s.physical_size,
            Self::NumberOfPixelsOnBorder => s.number_of_pixels_on_border as f64,
            Self::PerimeterOnBorder => s.perimeter_on_border,
            Self::FeretDiameter => s.feret_diameter.unwrap_or(0.0),
            Self::Elongation => s.elongation,
            Self::Perimeter => estimated(s.perimeter)?,
            Self::Roundness => estimated(s.roundness)?,
            Self::EquivalentSphericalRadius => s.equivalent_spherical_radius,
            Self::EquivalentSphericalPerimeter => s.equivalent_spherical_perimeter,
            Self::Flatness => s.flatness,
            Self::PerimeterOnBorderRatio => estimated(s.perimeter_on_border_ratio)?,
        })
    }
}

fn shape_values<L: Pixel>(
    labels: &Image<L>,
    attribute: ShapeAttribute,
) -> Result<BTreeMap<i64, f64>> {
    label_shape_statistics(labels, attribute.options())?
        .iter()
        .map(|(&l, s)| Ok((l, attribute.value(l, s)?)))
        .collect()
}

fn statistics_values<L: Pixel, F: Pixel>(
    labels: &Image<L>,
    feature: &Image<F>,
    attribute: StatisticsAttribute,
) -> Result<BTreeMap<i64, f64>> {
    use StatisticsAttribute as A;
    let options = match attribute {
        A::Shape(a) => a.options(),
        _ => LabelStatisticsOptions::default(),
    };
    label_intensity_statistics(labels, feature, options)?
        .iter()
        .map(|(&l, s)| {
            let i = &s.intensity;
            let value = match attribute {
                A::Shape(a) => a.value(l, &s.shape)?,
                A::Minimum => i.minimum,
                A::Maximum => i.maximum,
                A::Mean => i.mean,
                A::Sum => i.sum,
                A::StandardDeviation => i.standard_deviation,
                A::Variance => i.variance,
                A::Median => i.median,
                A::Kurtosis => i.kurtosis,
                A::Skewness => i.skewness,
                A::WeightedElongation => i.weighted_elongation,
                A::WeightedFlatness => i.weighted_flatness,
            };
            Ok((l, value))
        })
        .collect()
}

/// The objects that an opening removes.
fn below(values: &BTreeMap<i64, f64>, lambda: f64, reverse: bool) -> BTreeSet<i64> {
    values
        .iter()
        .filter(|&(_, &v)| if reverse { v > lambda } else { v < lambda })
        .map(|(&l, _)| l)
        .collect()
}

/// The labels from the largest attribute to the smallest, or the reverse.
/// Equal attributes are in label order.
fn ranked(values: &BTreeMap<i64, f64>, reverse: bool) -> Vec<i64> {
    let mut order: Vec<(i64, f64)> = values.iter().map(|(&l, &v)| (l, v)).collect();
    order.sort_by(|a, b| {
        let by_value = if reverse {
            a.1.total_cmp(&b.1)
        } else {
            b.1.total_cmp(&a.1)
        };
        by_value.then(a.0.cmp(&b.0))
    });
    order.into_iter().map(|(l, _)| l).collect()
}

fn beyond(values: &BTreeMap<i64, f64>, number: usize, reverse: bool) -> BTreeSet<i64> {
    ranked(values, reverse).into_iter().skip(number).collect()
}

/// The image with the objects in `removed` set to zero.
fn without<L: Pixel>(labels: &Image<L>, removed: &BTreeSet<i64>) -> Image<L> {
    labels.map(|v| {
        if removed.contains(&(v.to_f64() as i64)) {
            L::default()
        } else {
            v
        }
    })
}

/// A label as a pixel, if the pixel type can hold it.
fn pixel<L: Pixel>(label: i64) -> Result<L> {
    let value = L::from_f64(label as f64);
    if value.to_f64() == label as f64 {
        Ok(value)
    } else {
        Err(Error::invalid(format!(
            "label {label} does not fit in {}",
            L::TYPE
        )))
    }
}

fn renumbered<L: Pixel>(labels: &Image<L>, new: &BTreeMap<i64, L>) -> Image<L> {
    labels.map(|v| new.get(&(v.to_f64() as i64)).copied().unwrap_or(v))
}

fn numbered<L: Pixel>(labels: &Image<L>, order: &[i64]) -> Result<Image<L>> {
    let new = order
        .iter()
        .zip(1..)
        .map(|(&old, new)| Ok((old, pixel::<L>(new)?)))
        .collect::<Result<BTreeMap<_, _>>>()?;
    Ok(renumbered(labels, &new))
}

/// Removes the objects whose attribute is below `lambda`, or above it if
/// `reverse_ordering` (ITK's `LabelShapeOpeningImageFilter`).
///
/// # Errors
///
/// As [`label_shape_statistics`].
pub fn label_shape_opening<L: Pixel>(
    labels: &Image<L>,
    attribute: ShapeAttribute,
    lambda: f64,
    reverse_ordering: bool,
) -> Result<Image<L>> {
    let values = shape_values(labels, attribute)?;
    Ok(without(labels, &below(&values, lambda, reverse_ordering)))
}

/// Keeps the `number` objects with the largest attribute, or the smallest if
/// `reverse_ordering` (ITK's `LabelShapeKeepNObjectsImageFilter`). Of objects
/// with equal attributes the lower labels are kept; ITK's choice among them is
/// arbitrary.
///
/// # Errors
///
/// As [`label_shape_statistics`].
pub fn label_shape_keep_n_objects<L: Pixel>(
    labels: &Image<L>,
    number: usize,
    attribute: ShapeAttribute,
    reverse_ordering: bool,
) -> Result<Image<L>> {
    let values = shape_values(labels, attribute)?;
    Ok(without(labels, &beyond(&values, number, reverse_ordering)))
}

/// Renumbers the objects 1, 2, ... from the largest attribute to the smallest,
/// or the reverse (ITK's `ShapeRelabelImageFilter`). Equal attributes keep
/// their label order.
///
/// # Errors
///
/// As [`label_shape_statistics`], and if a new label does not fit the type.
pub fn shape_relabel<L: Pixel>(
    labels: &Image<L>,
    attribute: ShapeAttribute,
    reverse_ordering: bool,
) -> Result<Image<L>> {
    let values = shape_values(labels, attribute)?;
    numbered(labels, &ranked(&values, reverse_ordering))
}

/// [`label_shape_opening`] by a property of a feature image (ITK's
/// `LabelStatisticsOpeningImageFilter`).
///
/// # Errors
///
/// As [`label_intensity_statistics`].
pub fn label_statistics_opening<L: Pixel, F: Pixel>(
    labels: &Image<L>,
    feature: &Image<F>,
    attribute: StatisticsAttribute,
    lambda: f64,
    reverse_ordering: bool,
) -> Result<Image<L>> {
    let values = statistics_values(labels, feature, attribute)?;
    Ok(without(labels, &below(&values, lambda, reverse_ordering)))
}

/// [`label_shape_keep_n_objects`] by a property of a feature image (ITK's
/// `LabelStatisticsKeepNObjectsImageFilter`).
///
/// # Errors
///
/// As [`label_intensity_statistics`].
pub fn label_statistics_keep_n_objects<L: Pixel, F: Pixel>(
    labels: &Image<L>,
    feature: &Image<F>,
    number: usize,
    attribute: StatisticsAttribute,
    reverse_ordering: bool,
) -> Result<Image<L>> {
    let values = statistics_values(labels, feature, attribute)?;
    Ok(without(labels, &beyond(&values, number, reverse_ordering)))
}

/// [`shape_relabel`] by a property of a feature image (ITK's
/// `StatisticsRelabelImageFilter`).
///
/// # Errors
///
/// As [`label_intensity_statistics`], and if a new label does not fit the type.
pub fn statistics_relabel<L: Pixel, F: Pixel>(
    labels: &Image<L>,
    feature: &Image<F>,
    attribute: StatisticsAttribute,
    reverse_ordering: bool,
) -> Result<Image<L>> {
    let values = statistics_values(labels, feature, attribute)?;
    numbered(labels, &ranked(&values, reverse_ordering))
}

/// Which pixels of a binary image are its objects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BinaryOptions<T: Pixel> {
    /// The value of object pixels (`ForegroundValue`).
    pub foreground: T,
    /// What a removed object pixel becomes (`BackgroundValue`). Pixels that are
    /// neither are left alone.
    pub background: T,
    /// Which pixels connect into one object (`FullyConnected`).
    pub connectivity: Connectivity,
}

impl<T: Pixel> BinaryOptions<T> {
    /// Objects of `foreground`, connected by faces, removed to zero.
    #[must_use]
    pub fn new(foreground: T) -> Self {
        Self {
            foreground,
            background: T::default(),
            connectivity: Connectivity::Face,
        }
    }
}

/// The connected objects of a binary image.
fn objects<T: Pixel>(image: &Image<T>, options: BinaryOptions<T>) -> Result<Image<u32>> {
    let mask = image.map(|v| u8::from(v == options.foreground));
    Ok(connected_components(&mask, options.connectivity)?.labels)
}

fn removed_from<T: Pixel>(
    image: &Image<T>,
    objects: &Image<u32>,
    removed: &BTreeSet<i64>,
    background: T,
) -> Result<Image<T>> {
    image.zip_map(objects, |v, l| {
        if removed.contains(&i64::from(l)) {
            background
        } else {
            v
        }
    })
}

/// [`label_shape_opening`] of the connected objects of a binary image (ITK's
/// `BinaryShapeOpeningImageFilter`).
///
/// The objects are numbered from the largest, as [`connected_components`] does,
/// so [`ShapeAttribute::Label`] means that number; ITK numbers them in the
/// order it scans the image.
///
/// # Errors
///
/// As [`label_shape_statistics`].
pub fn binary_shape_opening<T: Pixel>(
    image: &Image<T>,
    options: BinaryOptions<T>,
    attribute: ShapeAttribute,
    lambda: f64,
    reverse_ordering: bool,
) -> Result<Image<T>> {
    let objects = objects(image, options)?;
    let values = shape_values(&objects, attribute)?;
    let removed = below(&values, lambda, reverse_ordering);
    removed_from(image, &objects, &removed, options.background)
}

/// [`label_shape_keep_n_objects`] of the connected objects of a binary image
/// (ITK's `BinaryShapeKeepNObjectsImageFilter`). Of objects with equal
/// attributes, the larger are kept, then those found first; ITK's choice among
/// them is arbitrary.
///
/// # Errors
///
/// As [`label_shape_statistics`].
pub fn binary_shape_keep_n_objects<T: Pixel>(
    image: &Image<T>,
    options: BinaryOptions<T>,
    number: usize,
    attribute: ShapeAttribute,
    reverse_ordering: bool,
) -> Result<Image<T>> {
    let objects = objects(image, options)?;
    let values = shape_values(&objects, attribute)?;
    let removed = beyond(&values, number, reverse_ordering);
    removed_from(image, &objects, &removed, options.background)
}

/// [`label_statistics_opening`] of the connected objects of a binary image
/// (ITK's `BinaryStatisticsOpeningImageFilter`).
///
/// # Errors
///
/// As [`label_intensity_statistics`].
pub fn binary_statistics_opening<T: Pixel, F: Pixel>(
    image: &Image<T>,
    feature: &Image<F>,
    options: BinaryOptions<T>,
    attribute: StatisticsAttribute,
    lambda: f64,
    reverse_ordering: bool,
) -> Result<Image<T>> {
    let objects = objects(image, options)?;
    let values = statistics_values(&objects, feature, attribute)?;
    let removed = below(&values, lambda, reverse_ordering);
    removed_from(image, &objects, &removed, options.background)
}

/// [`label_statistics_keep_n_objects`] of the connected objects of a binary
/// image (ITK's `BinaryStatisticsKeepNObjectsImageFilter`).
///
/// # Errors
///
/// As [`label_intensity_statistics`].
pub fn binary_statistics_keep_n_objects<T: Pixel, F: Pixel>(
    image: &Image<T>,
    feature: &Image<F>,
    options: BinaryOptions<T>,
    number: usize,
    attribute: StatisticsAttribute,
    reverse_ordering: bool,
) -> Result<Image<T>> {
    let objects = objects(image, options)?;
    let values = statistics_values(&objects, feature, attribute)?;
    let removed = beyond(&values, number, reverse_ordering);
    removed_from(image, &objects, &removed, options.background)
}

/// Replaces labels, all at once (ITK's `ChangeLabelLabelMapFilter`). A change to
/// zero removes the object; changes from zero are refused.
///
/// # Errors
///
/// If a change starts at zero or a label is not a whole number.
pub fn change_labels<L: Pixel>(labels: &Image<L>, changes: &[(L, L)]) -> Result<Image<L>> {
    labels_of(labels)?;
    let mut new = BTreeMap::new();
    for &(from, to) in changes {
        if from == L::default() {
            return Err(Error::invalid("the background cannot be relabelled"));
        }
        new.insert(from.to_f64() as i64, to);
    }
    Ok(renumbered(labels, &new))
}

/// Renumbers the objects 1, 2, ... in the order of their labels (ITK's
/// `RelabelLabelMapFilter`).
///
/// # Errors
///
/// If a label is not a whole number or a new one does not fit the type.
pub fn relabel_labels<L: Pixel>(labels: &Image<L>) -> Result<Image<L>> {
    let present: BTreeSet<i64> = labels_of(labels)?.into_iter().filter(|&l| l != 0).collect();
    numbered(labels, &present.into_iter().collect::<Vec<_>>())
}

/// Merges all objects into the one with the lowest label (ITK's
/// `AggregateLabelMapFilter`).
///
/// # Errors
///
/// If a label is not a whole number.
pub fn aggregate_labels<L: Pixel>(labels: &Image<L>) -> Result<Image<L>> {
    let lowest = labels_of(labels)?.into_iter().filter(|&l| l != 0).min();
    let Some(lowest) = lowest else {
        return Ok(labels.clone());
    };
    let value = pixel::<L>(lowest)?;
    Ok(labels.map(|v| if v == L::default() { v } else { value }))
}

/// The image where the label image holds `label`, and `background` elsewhere;
/// the reverse if `negated` (ITK's `LabelMapMaskImageFilter`, without its
/// cropping; see [`auto_crop_labels`] for that).
///
/// # Errors
///
/// If the two images do not occupy the same grid.
pub fn label_map_mask<L: Pixel, T: Pixel>(
    labels: &Image<L>,
    image: &Image<T>,
    label: L,
    background: T,
    negated: bool,
) -> Result<Image<T>> {
    image.zip_map(labels, |v, l| {
        if (l == label) == negated {
            background
        } else {
            v
        }
    })
}

/// Crops a label image to the bounding box of its objects, widened by `border`
/// pixels on each side where the image allows (ITK's
/// `AutoCropLabelMapFilter`). The result keeps its place in physical space.
///
/// # Errors
///
/// If there is no object, or `border` does not have one value per axis.
pub fn auto_crop_labels<L: Pixel>(labels: &Image<L>, border: &[usize]) -> Result<Image<L>> {
    let geometry = labels.geometry();
    let ndim = geometry.ndim();
    if border.len() != ndim {
        return Err(Error::invalid(format!("the border needs {ndim} values")));
    }
    let mut low = geometry.size4();
    let mut high = [0; itk_core::MAX_DIM];
    let mut any = false;
    for (p, &v) in labels.data().iter().enumerate() {
        if v != L::default() {
            any = true;
            let index = geometry.index_of(p);
            for a in 0..ndim {
                low[a] = low[a].min(index[a]);
                high[a] = high[a].max(index[a]);
            }
        }
    }
    if !any {
        return Err(Error::invalid("there is no object to crop to"));
    }
    let start: Vec<usize> = (0..ndim)
        .map(|a| low[a].saturating_sub(border[a]))
        .collect();
    let size: Vec<usize> = (0..ndim)
        .map(|a| {
            let end = high[a]
                .saturating_add(border[a])
                .min(geometry.size()[a] - 1);
            end - start[a] + 1
        })
        .collect();
    itk_filter::region_of_interest(labels, &start, &size)
}

/// Every pixel that is not `foreground` becomes `foreground`, and the others
/// `background` (ITK's `BinaryNotImageFilter`).
#[must_use]
pub fn binary_not<T: Pixel>(image: &Image<T>, foreground: T, background: T) -> Image<T> {
    image.map(|v| {
        if v == foreground {
            background
        } else {
            foreground
        }
    })
}

/// The pixels for which `inside` holds that are connected to one of `seeds`.
fn reached<T: Pixel>(
    image: &Image<T>,
    connectivity: Connectivity,
    inside: impl Fn(usize) -> bool,
    seeds: impl Fn(usize) -> bool,
) -> Vec<bool> {
    let geometry = image.geometry();
    let moves = match connectivity {
        Connectivity::Face => 1,
        Connectivity::Full => geometry.ndim(),
    };
    let steps = neighborhood(geometry.ndim(), moves);
    let size = geometry.size4();
    let strides = geometry.strides();
    let mut out = vec![false; geometry.len()];
    let mut stack: Vec<usize> = (0..geometry.len())
        .filter(|&p| inside(p) && seeds(p))
        .collect();
    for &p in &stack {
        out[p] = true;
    }
    while let Some(p) = stack.pop() {
        let index = geometry.index_of(p);
        for step in &steps {
            if let Some(q) = step_from(&index, step, &size, &strides)
                && !out[q]
                && inside(q)
            {
                out[q] = true;
                stack.push(q);
            }
        }
    }
    out
}

/// Keeps the objects of `mask` that contain a foreground pixel of `marker`
/// (ITK's `BinaryReconstructionByDilationImageFilter`).
///
/// # Errors
///
/// If the two images do not occupy the same grid.
pub fn binary_reconstruction_by_dilation<T: Pixel>(
    marker: &Image<T>,
    mask: &Image<T>,
    options: BinaryOptions<T>,
) -> Result<Image<T>> {
    if !mask.geometry().same_grid(marker.geometry()) {
        return Err(Error::invalid(
            "marker and mask do not occupy the same grid",
        ));
    }
    let keep = reached(
        mask,
        options.connectivity,
        |p| mask.data()[p] == options.foreground,
        |p| marker.data()[p] == options.foreground,
    );
    let mut out = mask.clone();
    for (v, keep) in out.data_mut().iter_mut().zip(keep) {
        if *v == options.foreground && !keep {
            *v = options.background;
        }
    }
    Ok(out)
}

/// Fills the parts of the background of `mask` that contain no background pixel
/// of `marker` (ITK's `BinaryReconstructionByErosionImageFilter`).
/// [`BinaryOptions::background`] is not used.
///
/// # Errors
///
/// If the two images do not occupy the same grid.
pub fn binary_reconstruction_by_erosion<T: Pixel>(
    marker: &Image<T>,
    mask: &Image<T>,
    options: BinaryOptions<T>,
) -> Result<Image<T>> {
    if !mask.geometry().same_grid(marker.geometry()) {
        return Err(Error::invalid(
            "marker and mask do not occupy the same grid",
        ));
    }
    let keep = reached(
        mask,
        options.connectivity,
        |p| mask.data()[p] != options.foreground,
        |p| marker.data()[p] != options.foreground,
    );
    let mut out = mask.clone();
    for (v, keep) in out.data_mut().iter_mut().zip(keep) {
        if !keep {
            *v = options.foreground;
        }
    }
    Ok(out)
}

/// Removes the objects that do not touch the border of the image (ITK's
/// `BinaryGrindPeakImageFilter`).
#[must_use]
pub fn binary_grind_peak<T: Pixel>(image: &Image<T>, options: BinaryOptions<T>) -> Image<T> {
    let geometry = image.geometry();
    let keep = reached(
        image,
        options.connectivity,
        |p| image.data()[p] == options.foreground,
        |p| {
            let index = geometry.index_of(p);
            (0..geometry.ndim()).any(|a| index[a] == 0 || index[a] + 1 == geometry.size()[a])
        },
    );
    let mut out = image.clone();
    for (v, keep) in out.data_mut().iter_mut().zip(keep) {
        if *v == options.foreground && !keep {
            *v = options.background;
        }
    }
    out
}
