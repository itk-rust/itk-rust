//! Shape and intensity statistics of the objects of a label image (ITK module
//! `ITKLabelMap`).
//!
//! A label image stands for ITK's `LabelMap`: every non-zero value is one
//! object, whether or not its pixels are connected. Labels must be whole
//! numbers.

// The small matrix loops read better with indices.
#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;

use itk_core::{Error, Image, MAX_DIM, Pixel, PixelType, Point, Result};
use itk_filter::for_each_chunk;

use crate::distance_lines::{distance_spacing, neighborhood, step_from};

/// The geometry of one object (ITK's `ShapeLabelObject`). Lengths are in
/// millimetres; vectors have one entry per axis.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeStatistics {
    /// Pixels with the label.
    pub number_of_pixels: usize,
    /// Their total area, volume, or hypervolume.
    pub physical_size: f64,
    /// The mean physical position of the pixel centres.
    pub centroid: Vec<f64>,
    /// The first index of the bounding box.
    pub bounding_box_index: Vec<usize>,
    /// The size of the bounding box.
    pub bounding_box_size: Vec<usize>,
    /// Pixels on the border of the image.
    pub number_of_pixels_on_border: usize,
    /// The size of the pixel faces that lie on the border of the image.
    pub perimeter_on_border: f64,
    /// The eigenvalues of the covariance of the pixel centres, ascending.
    pub principal_moments: Vec<f64>,
    /// The eigenvectors in the same order, as rows, row-major. Each has its
    /// largest component positive, except that the last is reversed if that is
    /// what makes a rotation. ITK's signs can differ, and axes of equal
    /// moments are arbitrary in both.
    pub principal_axes: Vec<f64>,
    /// The square root of the ratio of the largest moment to the next.
    pub elongation: f64,
    /// The square root of the ratio of the second moment to the smallest.
    pub flatness: f64,
    /// The radius of the ball of the same size.
    pub equivalent_spherical_radius: f64,
    /// The surface of that ball.
    pub equivalent_spherical_perimeter: f64,
    /// The diameters of the ellipsoid of the same size and moment ratios.
    pub equivalent_ellipsoid_diameter: Vec<f64>,
    /// The perimeter (2D) or surface area (3D), estimated from intercept counts
    /// by the Crofton formula, as ITK does. `None` in 1D and 4D.
    pub perimeter: Option<f64>,
    /// `equivalent_spherical_perimeter / perimeter`.
    pub roundness: Option<f64>,
    /// `perimeter_on_border / perimeter`.
    pub perimeter_on_border_ratio: Option<f64>,
    /// The largest distance between two pixel centres, if asked for.
    pub feret_diameter: Option<f64>,
}

/// The values of a second image over one object (ITK's
/// `StatisticsLabelObject`).
#[derive(Clone, Debug, PartialEq)]
pub struct IntensityStatistics {
    /// The smallest value.
    pub minimum: f64,
    /// The largest value.
    pub maximum: f64,
    /// The sum of the values.
    pub sum: f64,
    /// The mean value.
    pub mean: f64,
    /// The unbiased variance; zero for one pixel.
    pub variance: f64,
    /// The square root of the variance.
    pub standard_deviation: f64,
    /// The third central moment over `variance^1.5`, as ITK computes it.
    pub skewness: f64,
    /// The fourth central moment over `variance^2`, less 3, as ITK computes it.
    pub kurtosis: f64,
    /// The median; see [`LabelStatisticsOptions::bins`].
    pub median: f64,
    /// The index of the smallest value, the last one if several have it.
    pub minimum_index: Vec<usize>,
    /// The index of the largest value, the last one if several have it.
    pub maximum_index: Vec<usize>,
    /// The value-weighted mean position. Not a number if the sum is zero.
    pub center_of_gravity: Vec<f64>,
    /// The eigenvalues of the value-weighted covariance, including the spread
    /// of a pixel (`spacing^2 / 12` along each axis), ascending. ITK adds that
    /// spread without applying the direction matrix, so the two differ for
    /// oblique images.
    pub weighted_principal_moments: Vec<f64>,
    /// The eigenvectors, as [`ShapeStatistics::principal_axes`].
    pub weighted_principal_axes: Vec<f64>,
    /// As [`ShapeStatistics::elongation`], of the weighted moments.
    pub weighted_elongation: f64,
    /// As [`ShapeStatistics::flatness`], of the weighted moments.
    pub weighted_flatness: f64,
}

/// One object of [`label_intensity_statistics`].
#[derive(Clone, Debug, PartialEq)]
pub struct ObjectStatistics {
    /// Where the object is.
    pub shape: ShapeStatistics,
    /// What the feature image holds there.
    pub intensity: IntensityStatistics,
}

/// What to compute.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LabelStatisticsOptions {
    /// Compute Feret diameters, which takes time quadratic in the size of an
    /// object's surface (ITK's `ComputeFeretDiameter`, off by default).
    pub compute_feret_diameter: bool,
    /// The histogram bins for medians (`NumberOfBins`). By default 8- and
    /// 16-bit integer features give exact medians, as ITK's default bins do,
    /// and other types use 128 bins between the smallest and largest value of
    /// the whole feature image, reporting bin centres.
    pub bins: Option<usize>,
}

/// The label at each pixel, refusing values that are not whole numbers.
pub(crate) fn labels_of<L: Pixel>(labels: &Image<L>) -> Result<Vec<i64>> {
    labels
        .data()
        .iter()
        .map(|v| {
            let v = v.to_f64();
            // Every whole number of this size is exact in both types.
            if v.fract() == 0.0 && v.abs() <= 9e15 {
                Ok(v as i64)
            } else {
                Err(Error::invalid(format!("label {v} is not a whole number")))
            }
        })
        .collect()
}

/// Accumulated over the pixels of one label.
struct Shape {
    count: usize,
    first: [usize; MAX_DIM],
    low: [usize; MAX_DIM],
    high: [usize; MAX_DIM],
    /// Sums of the index offsets from `first`, and of their products.
    sum: [f64; MAX_DIM],
    products: [[f64; MAX_DIM]; MAX_DIM],
    border: usize,
    faces: [u64; MAX_DIM],
    /// Intercepts by the number of axes a direction moves along, as a bit set
    /// of those axes.
    intercepts: [u64; 27],
    surface: Vec<usize>,
}

/// Crofton weights of a direction moving along one, two, or three axes: its
/// share of the circle, or of the sphere (the area of its Voronoi cell).
const WEIGHTS_2D: [f64; 2] = [0.25, 0.25];
const WEIGHTS_3D: [f64; 3] = [
    0.091_555_782_409_52,
    0.073_961_255_752_15,
    0.070_391_279_564_63,
];

/// The shape of every labelled object (ITK's `LabelImageToShapeLabelMapFilter`).
///
/// # Errors
///
/// If a label is not a whole number, or the axes are not perpendicular unit
/// vectors.
pub fn label_shape_statistics<L: Pixel>(
    labels: &Image<L>,
    options: LabelStatisticsOptions,
) -> Result<BTreeMap<i64, ShapeStatistics>> {
    shapes(labels, &labels_of(labels)?, options.compute_feret_diameter)
}

fn shapes<L: Pixel>(
    image: &Image<L>,
    labels: &[i64],
    feret: bool,
) -> Result<BTreeMap<i64, ShapeStatistics>> {
    let geometry = image.geometry();
    let spacing = distance_spacing(geometry, true)?;
    let ndim = geometry.ndim();
    let size = geometry.size4();
    let strides = geometry.strides();
    // Half of the directions; the other half is their opposites.
    let directions: Vec<[isize; MAX_DIM]> = if ndim == 2 || ndim == 3 {
        neighborhood(ndim, ndim)
            .into_iter()
            .filter(|s| s.iter().rev().find(|&&v| v != 0) == Some(&1))
            .collect()
    } else {
        Vec::new()
    };
    let mut found: BTreeMap<i64, Shape> = BTreeMap::new();
    for (p, &label) in labels.iter().enumerate() {
        if label == 0 {
            continue;
        }
        let index = geometry.index_of(p);
        let s = found.entry(label).or_insert_with(|| Shape {
            count: 0,
            first: index,
            low: index,
            high: index,
            sum: [0.0; MAX_DIM],
            products: [[0.0; MAX_DIM]; MAX_DIM],
            border: 0,
            faces: [0; MAX_DIM],
            intercepts: [0; 27],
            surface: Vec::new(),
        });
        s.count += 1;
        let d: [f64; MAX_DIM] = std::array::from_fn(|a| index[a] as f64 - s.first[a] as f64);
        let mut border = false;
        // A pixel inside a run of its label along some axis cannot be an end of
        // the longest chord.
        let mut extreme = true;
        for a in 0..ndim {
            s.low[a] = s.low[a].min(index[a]);
            s.high[a] = s.high[a].max(index[a]);
            s.sum[a] += d[a];
            for b in 0..ndim {
                s.products[a][b] += d[a] * d[b];
            }
            let low = index[a] == 0;
            let high = index[a] + 1 == size[a];
            border |= low || high;
            s.faces[a] += u64::from(low) + u64::from(high);
            if feret
                && !low
                && !high
                && labels[p - strides[a]] == label
                && labels[p + strides[a]] == label
            {
                extreme = false;
            }
        }
        s.border += usize::from(border);
        if feret && extreme {
            s.surface.push(p);
        }
        for (k, step) in directions.iter().enumerate() {
            for sign in [1, -1] {
                let q = step_from(&index, &step.map(|v| v * sign), &size, &strides);
                if q.is_none_or(|q| labels[q] != label) {
                    s.intercepts[k] += 1;
                }
            }
        }
    }

    let pixel: f64 = spacing[..ndim].iter().product();
    let unit_ball = match ndim {
        1 => 2.0,
        2 => std::f64::consts::PI,
        3 => 4.0 * std::f64::consts::PI / 3.0,
        _ => std::f64::consts::PI.powi(2) / 2.0,
    };
    let mut out = BTreeMap::new();
    for (label, s) in found {
        let n = s.count as f64;
        let mean: [f64; MAX_DIM] = std::array::from_fn(|a| s.sum[a] / n);
        let center: [f64; MAX_DIM] = std::array::from_fn(|a| s.first[a] as f64 + mean[a]);
        let centroid = geometry.index_to_point(&center)[..ndim].to_vec();
        let mut covariance = [[0.0; MAX_DIM]; MAX_DIM];
        for a in 0..ndim {
            for b in 0..ndim {
                covariance[a][b] = s.products[a][b] / n - mean[a] * mean[b];
            }
        }
        let (moments, axes) = principal(image, &covariance);
        let physical_size = n * pixel;
        let radius = (physical_size / unit_ball).powf(1.0 / ndim as f64);
        let sphere = ndim as f64 * unit_ball * radius.powi(ndim as i32 - 1);
        let volume: f64 = moments.iter().product();
        let diameters = moments
            .iter()
            .map(|m| {
                if volume > 0.0 {
                    2.0 * radius * (m / volume.powf(1.0 / ndim as f64)).sqrt()
                } else {
                    0.0
                }
            })
            .collect();
        let on_border: f64 = (0..ndim)
            .map(|a| s.faces[a] as f64 * pixel / spacing[a])
            .sum();
        let perimeter = (!directions.is_empty()).then(|| {
            let total: f64 = directions
                .iter()
                .zip(&s.intercepts)
                .map(|(step, &count)| {
                    let moves = step.iter().filter(|&&v| v != 0).count();
                    let weight = if ndim == 2 {
                        WEIGHTS_2D[moves - 1]
                    } else {
                        WEIGHTS_3D[moves - 1]
                    };
                    let length = (0..ndim)
                        .map(|a| (step[a] as f64 * spacing[a]).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    weight * count as f64 * pixel / length
                })
                .sum();
            total
                * if ndim == 2 {
                    std::f64::consts::FRAC_PI_2
                } else {
                    2.0
                }
        });
        let feret_diameter = feret.then(|| longest_chord(image, &s.surface));
        out.insert(
            label,
            ShapeStatistics {
                number_of_pixels: s.count,
                physical_size,
                centroid,
                bounding_box_index: s.low[..ndim].to_vec(),
                bounding_box_size: (0..ndim).map(|a| s.high[a] - s.low[a] + 1).collect(),
                number_of_pixels_on_border: s.border,
                perimeter_on_border: on_border,
                elongation: elongation(&moments),
                flatness: flatness(&moments),
                principal_moments: moments,
                principal_axes: axes,
                equivalent_spherical_radius: radius,
                equivalent_spherical_perimeter: sphere,
                equivalent_ellipsoid_diameter: diameters,
                perimeter,
                roundness: perimeter.map(|p| sphere / p),
                perimeter_on_border_ratio: perimeter.map(|p| on_border / p),
                feret_diameter,
            },
        );
    }
    Ok(out)
}

fn ratio(large: f64, small: f64) -> f64 {
    if small == 0.0 {
        0.0
    } else {
        (large / small).sqrt()
    }
}

fn elongation(moments: &[f64]) -> f64 {
    match moments {
        [.., a, b] => ratio(*b, *a),
        _ => 0.0,
    }
}

fn flatness(moments: &[f64]) -> f64 {
    match moments {
        [a, b, ..] => ratio(*b, *a),
        _ => 0.0,
    }
}

fn longest_chord<L: Pixel>(image: &Image<L>, pixels: &[usize]) -> f64 {
    let geometry = image.geometry();
    let points: Vec<Point> = pixels.iter().map(|&p| geometry.point_of(p)).collect();
    let mut farthest = vec![0.0f64; points.len()];
    for_each_chunk(&mut farthest, |start, chunk| {
        for (k, out) in chunk.iter_mut().enumerate() {
            let a = &points[start + k];
            *out = points[start + k..]
                .iter()
                .map(|b| a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum())
                .fold(0.0, f64::max);
        }
    });
    farthest.into_iter().fold(0.0, f64::max).sqrt()
}

/// The eigenvalues, ascending, and eigenvectors (rows) of the physical
/// covariance that an index covariance stands for.
fn principal<L: Pixel>(
    image: &Image<L>,
    index: &[[f64; MAX_DIM]; MAX_DIM],
) -> (Vec<f64>, Vec<f64>) {
    let geometry = image.geometry();
    let n = geometry.ndim();
    let linear = |r: usize, c: usize| geometry.direction_at(r, c) * geometry.spacing()[c];
    let mut matrix = [[0.0; MAX_DIM]; MAX_DIM];
    for r in 0..n {
        for c in 0..n {
            for i in 0..n {
                for j in 0..n {
                    matrix[r][c] += linear(r, i) * index[i][j] * linear(c, j);
                }
            }
        }
    }
    eigen(matrix, n)
}

/// Jacobi's method for a symmetric matrix.
fn eigen(mut a: [[f64; MAX_DIM]; MAX_DIM], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = [[0.0; MAX_DIM]; MAX_DIM];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let scale: f64 = a.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
    for _sweep in 0..64 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].abs() <= scale * 1e-15 {
                    continue;
                }
                rotated = true;
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for row in a.iter_mut().chain(v.iter_mut()) {
                    let (x, y) = (row[p], row[q]);
                    row[p] = c * x - s * y;
                    row[q] = s * x + c * y;
                }
                for k in 0..MAX_DIM {
                    let (x, y) = (a[p][k], a[q][k]);
                    a[p][k] = c * x - s * y;
                    a[q][k] = s * x + c * y;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| a[x][x].total_cmp(&a[y][y]));
    let values = order
        .iter()
        .map(|&i| {
            // Rounding of a flat object must not leave a tiny moment.
            if a[i][i].abs() <= scale * 1e-12 {
                0.0
            } else {
                a[i][i]
            }
        })
        .collect();
    let mut axes: Vec<[f64; MAX_DIM]> = order
        .iter()
        .map(|&i| {
            let column: [f64; MAX_DIM] = std::array::from_fn(|r| v[r][i]);
            let largest = column
                .iter()
                .copied()
                .fold(0.0f64, |m, x| if x.abs() > m.abs() + 1e-9 { x } else { m });
            column.map(|x| if largest < 0.0 { -x } else { x })
        })
        .collect();
    if determinant(&axes, n) < 0.0
        && let Some(last) = axes.last_mut()
    {
        *last = last.map(|x| -x);
    }
    let rows = axes.iter().flat_map(|row| row[..n].to_vec()).collect();
    (values, rows)
}

fn determinant(rows: &[[f64; MAX_DIM]], n: usize) -> f64 {
    let mut m = rows.to_vec();
    let mut det = 1.0;
    for c in 0..n {
        let Some(p) = (c..n).max_by(|&x, &y| m[x][c].abs().total_cmp(&m[y][c].abs())) else {
            return 0.0;
        };
        if m[p][c] == 0.0 {
            return 0.0;
        }
        if p != c {
            m.swap(p, c);
            det = -det;
        }
        det *= m[c][c];
        for r in c + 1..n {
            let f = m[r][c] / m[c][c];
            for k in c..n {
                m[r][k] -= f * m[c][k];
            }
        }
    }
    det
}

/// The histogram that ITK's default bins give every value of an 8- or 16-bit
/// integer type a bin of its own.
fn exact_median(pixel: PixelType, bins: Option<usize>) -> bool {
    match pixel {
        PixelType::U8 | PixelType::I8 => bins.is_none_or(|b| b == 1 << 8),
        PixelType::U16 | PixelType::I16 => bins.is_none_or(|b| b == 1 << 16),
        _ => false,
    }
}

/// Shape and intensity statistics of every labelled object (ITK's
/// `LabelImageToStatisticsLabelMapFilter`).
///
/// # Errors
///
/// As [`label_shape_statistics`], and if the grids differ, the feature image
/// has a value that is not finite, or `bins` is zero.
pub fn label_intensity_statistics<L: Pixel, F: Pixel>(
    labels: &Image<L>,
    feature: &Image<F>,
    options: LabelStatisticsOptions,
) -> Result<BTreeMap<i64, ObjectStatistics>> {
    let geometry = labels.geometry();
    if !geometry.same_grid(feature.geometry()) {
        return Err(Error::invalid(
            "the label and feature images do not occupy the same grid",
        ));
    }
    if options.bins == Some(0) {
        return Err(Error::invalid("the histogram needs at least one bin"));
    }
    let (mut lowest, mut highest) = (f64::INFINITY, f64::NEG_INFINITY);
    for v in feature.data() {
        let v = v.to_f64();
        if !v.is_finite() {
            return Err(Error::invalid("the feature image is not finite everywhere"));
        }
        lowest = lowest.min(v);
        highest = highest.max(v);
    }
    let bins = options.bins.unwrap_or(128);
    let width = (highest - lowest) / bins as f64;
    let centre = |v: f64| {
        if exact_median(F::TYPE, options.bins) || width <= 0.0 {
            v
        } else {
            let bin = ((v - lowest) / width).floor().min((bins - 1) as f64);
            lowest + (bin + 0.5) * width
        }
    };

    let label = labels_of(labels)?;
    let shapes = shapes(labels, &label, options.compute_feret_diameter)?;
    let mut members: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (p, &l) in label.iter().enumerate() {
        if l != 0 {
            members.entry(l).or_default().push(p);
        }
    }
    let ndim = geometry.ndim();
    let mut out = BTreeMap::new();
    for ((l, shape), pixels) in shapes.into_iter().zip(members.into_values()) {
        let n = pixels.len() as f64;
        let value = |p: usize| feature.data()[p].to_f64();
        let (mut minimum, mut maximum) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut at_minimum, mut at_maximum) = (0, 0);
        let mut sum = 0.0;
        let mut weighted = [0.0; MAX_DIM];
        for &p in &pixels {
            let v = value(p);
            if v <= minimum {
                (minimum, at_minimum) = (v, p);
            }
            if v >= maximum {
                (maximum, at_maximum) = (v, p);
            }
            sum += v;
            for (w, i) in weighted.iter_mut().zip(geometry.index_of(p)) {
                *w += v * i as f64;
            }
        }
        let mean = sum / n;
        let center = weighted.map(|w| w / sum);
        let (mut m2, mut m3, mut m4) = (0.0, 0.0, 0.0);
        let mut covariance = [[0.0; MAX_DIM]; MAX_DIM];
        for &p in &pixels {
            let v = value(p);
            let d = v - mean;
            m2 += d * d;
            m3 += d * d * d;
            m4 += d * d * d * d;
            let index = geometry.index_of(p);
            for a in 0..ndim {
                for b in 0..ndim {
                    covariance[a][b] +=
                        v * (index[a] as f64 - center[a]) * (index[b] as f64 - center[b]);
                }
            }
        }
        let variance = if pixels.len() > 1 {
            m2 / (n - 1.0)
        } else {
            0.0
        };
        let (skewness, kurtosis) = if variance > 0.0 {
            (
                m3 / n / variance.powf(1.5),
                m4 / n / (variance * variance) - 3.0,
            )
        } else {
            (0.0, 0.0)
        };
        let (moments, axes, gravity) = if sum == 0.0 {
            (
                vec![f64::NAN; ndim],
                vec![f64::NAN; ndim * ndim],
                vec![f64::NAN; ndim],
            )
        } else {
            for (a, row) in covariance.iter_mut().enumerate().take(ndim) {
                for c in row.iter_mut() {
                    *c /= sum;
                }
                row[a] += 1.0 / 12.0;
            }
            let (moments, axes) = principal(labels, &covariance);
            let gravity = geometry.index_to_point(&center)[..ndim].to_vec();
            (moments, axes, gravity)
        };
        let mut values: Vec<f64> = pixels.iter().map(|&p| value(p)).collect();
        values.sort_by(f64::total_cmp);
        let median =
            (centre(values[(values.len() - 1) / 2]) + centre(values[values.len() / 2])) / 2.0;
        let intensity = IntensityStatistics {
            minimum,
            maximum,
            sum,
            mean,
            variance,
            standard_deviation: variance.sqrt(),
            skewness,
            kurtosis,
            median,
            minimum_index: geometry.index_of(at_minimum)[..ndim].to_vec(),
            maximum_index: geometry.index_of(at_maximum)[..ndim].to_vec(),
            center_of_gravity: gravity,
            weighted_elongation: elongation(&moments),
            weighted_flatness: flatness(&moments),
            weighted_principal_moments: moments,
            weighted_principal_axes: axes,
        };
        out.insert(l, ObjectStatistics { shape, intensity });
    }
    Ok(out)
}
