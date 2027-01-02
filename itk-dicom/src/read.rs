use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use dicom_core::Tag;
use dicom_dictionary_std::tags;
use dicom_object::{DefaultDicomObject, InMemDicomObject, open_file};
use itk_core::{AnyImage, Error, Geometry, Image, Result};

use crate::guard;

/// The most pixels accepted in one volume.
const PIXEL_LIMIT: usize = 1 << 31;

struct Slice {
    columns: usize,
    rows: usize,
    frames: usize,
    /// Row then column spacing, as DICOM orders them.
    pixel_spacing: [f64; 2],
    /// The frame or slice step. Negative, in a multi-frame file, when frames
    /// run against the slice normal.
    between_slices: Option<f64>,
    position: [f64; 3],
    orientation: [f64; 6],
    positioned: bool,
    instance: i32,
    values: Vec<f64>,
    integral: bool,
}

/// Object classes that carry no image: reports, presentation states, structure
/// sets and plans, encapsulated documents, waveforms, raw data, and the
/// directory index. Matched by prefix.
const NOT_IMAGES: [&str; 11] = [
    "1.2.840.10008.1.3.10",
    "1.2.840.10008.5.1.4.1.1.9.",
    "1.2.840.10008.5.1.4.1.1.11.",
    "1.2.840.10008.5.1.4.1.1.66",
    "1.2.840.10008.5.1.4.1.1.67",
    "1.2.840.10008.5.1.4.1.1.88.",
    "1.2.840.10008.5.1.4.1.1.104.",
    "1.2.840.10008.5.1.4.1.1.481.3",
    "1.2.840.10008.5.1.4.1.1.481.4",
    "1.2.840.10008.5.1.4.1.1.481.5",
    "1.2.840.10008.5.1.4.1.1.481.8",
];

/// Whether an object has no image and is of a class that never has one. An
/// image object that lost its pixels is not skipped: it is an error.
fn is_not_an_image(object: &DefaultDicomObject) -> bool {
    let absent = |tag| object.element_opt(tag).ok().flatten().is_none();
    let class = text(object, tags::SOP_CLASS_UID).unwrap_or_default();
    absent(tags::ROWS)
        && absent(tags::COLUMNS)
        && absent(tags::PIXEL_DATA)
        && NOT_IMAGES.iter().any(|prefix| class.starts_with(prefix))
}

/// Says which file an error was about, without changing what kind it is.
fn naming(path: &Path, error: Error) -> Error {
    let name = path.display();
    match error {
        Error::Unsupported(m) => Error::unsupported(format!("{name}: {m}")),
        Error::Format(m) => Error::format(format!("{name}: {m}")),
        Error::Io(e) => Error::Io(std::io::Error::new(e.kind(), format!("{name}: {e}"))),
        other => other,
    }
}

/// Checks and parses a file. See [`guard::check`] for `series`.
fn open(path: &Path, series: &mut Option<String>) -> Result<DefaultDicomObject> {
    guard::check(path, series).map_err(|e| naming(path, e))?;
    open_file(path).map_err(|e| Error::format(format!("{}: {e}", path.display())))
}

fn text(object: &DefaultDicomObject, tag: Tag) -> Option<String> {
    let value = object.element_opt(tag).ok().flatten()?.to_str().ok()?;
    Some(value.trim_end_matches(['\0', ' ']).to_string())
}

fn floats<const N: usize>(object: &InMemDicomObject, tag: Tag) -> Result<Option<[f64; N]>> {
    let Some(element) = object.element_opt(tag).ok().flatten() else {
        return Ok(None);
    };
    // A scanner may leave the slice thickness empty, meaning it is not given.
    // Empty geometry or scaling is still refused rather than defaulted.
    let optional = [tags::SLICE_THICKNESS, tags::SPACING_BETWEEN_SLICES].contains(&tag);
    if optional && element.to_str().is_ok_and(|text| text.trim().is_empty()) {
        return Ok(None);
    }
    let values = element
        .to_multi_float64()
        .map_err(|e| Error::format(format!("DICOM {tag}: {e}")))?;
    let values: [f64; N] = values
        .try_into()
        .map_err(|_| Error::format(format!("DICOM {tag} needs {N} values")))?;
    Ok(Some(values))
}

fn integer(object: &DefaultDicomObject, tag: Tag) -> Result<usize> {
    object
        .element(tag)
        .map_err(|_| Error::format(format!("DICOM {tag} is missing")))?
        .to_int::<u32>()
        .map(|v| v as usize)
        .map_err(|e| Error::format(format!("DICOM {tag}: {e}")))
}

/// The signed frame step of an RT dose grid, from its frame offsets.
fn dose_step(
    object: &DefaultDicomObject,
    frames: usize,
    position: Option<[f64; 3]>,
    orientation: Option<[f64; 6]>,
) -> Result<Option<f64>> {
    let Some(element) = object
        .element_opt(tags::GRID_FRAME_OFFSET_VECTOR)
        .ok()
        .flatten()
    else {
        return Ok(None);
    };
    if frames < 2 {
        return Ok(None);
    }
    let offsets = element
        .to_multi_float64()
        .map_err(|e| Error::format(format!("DICOM frame offsets: {e}")))?;
    if offsets.len() != frames {
        return Err(Error::format("DICOM needs one frame offset per frame"));
    }
    let step = (offsets[frames - 1] - offsets[0]) / (frames - 1) as f64;
    let uneven = offsets
        .iter()
        .enumerate()
        .any(|(k, v)| (v - offsets[0] - step * k as f64).abs() > 0.01 * step.abs());
    if !(step.is_finite() && step.abs() > 1e-4) || uneven {
        return Err(Error::unsupported("uneven dose frame spacing"));
    }
    // Offsets start at zero, measured along the slice normal, or are the
    // patient z of each plane, which is read only for planes facing +z.
    if offsets[0].abs() > 1e-4 {
        let z = position.map(|p| p[2]);
        let faces_up = orientation.is_some_and(|o| normal(&o)[2] > 0.999);
        if !(faces_up && z.is_some_and(|z| (z - offsets[0]).abs() < 1e-2)) {
            return Err(Error::unsupported(
                "DICOM frame offsets that are not relative to the first frame",
            ));
        }
    }
    Ok(Some(step))
}

fn parse(object: &DefaultDicomObject) -> Result<Slice> {
    // Enhanced multi-frame objects keep geometry in functional groups. Reading
    // them without it would invent spacing and orientation.
    if object
        .element_opt(tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE)
        .ok()
        .flatten()
        .is_some()
    {
        return Err(Error::unsupported("enhanced multi-frame DICOM"));
    }
    if integer(object, tags::SAMPLES_PER_PIXEL)? != 1 {
        return Err(Error::unsupported("colour DICOM"));
    }
    let rows = integer(object, tags::ROWS)?;
    let columns = integer(object, tags::COLUMNS)?;
    let frames = integer(object, tags::NUMBER_OF_FRAMES).unwrap_or(1).max(1);
    if object
        .element_opt(tags::MODALITY_LUT_SEQUENCE)
        .ok()
        .flatten()
        .is_some()
    {
        return Err(Error::unsupported("DICOM with a modality lookup table"));
    }
    let allocated = integer(object, tags::BITS_ALLOCATED)?;
    let stored = integer(object, tags::BITS_STORED)?;
    let signed = integer(object, tags::PIXEL_REPRESENTATION)? == 1;
    if !matches!(allocated, 8 | 16 | 32) || stored == 0 || stored > allocated {
        return Err(Error::unsupported(format!(
            "DICOM with {stored} bits stored in {allocated}"
        )));
    }
    if integer(object, tags::HIGH_BIT).is_ok_and(|high| high + 1 != stored) {
        return Err(Error::unsupported(
            "DICOM whose high bit is not one less than the bits stored",
        ));
    }
    let count = rows
        .checked_mul(columns)
        .and_then(|n| n.checked_mul(frames))
        .filter(|&n| n > 0 && n <= PIXEL_LIMIT)
        .ok_or_else(|| Error::format("DICOM image size"))?;

    let pixels = object
        .element(tags::PIXEL_DATA)
        .map_err(|_| Error::format("DICOM has no pixel data"))?;
    let bytes = pixels
        .to_bytes()
        .map_err(|e| Error::format(format!("DICOM pixel data: {e}")))?;
    let width = allocated / 8;
    if bytes.len() < count * width {
        return Err(Error::format("DICOM pixel data is truncated"));
    }

    let number = |tag| -> Result<Option<f64>> { Ok(floats::<1>(object, tag)?.map(|v| v[0])) };
    // An RT dose grid has a scaling of its own, to its dose units.
    let dose_scaling = number(tags::DOSE_GRID_SCALING)?.unwrap_or(1.0);
    let slope = number(tags::RESCALE_SLOPE)?.unwrap_or(1.0) * dose_scaling;
    let intercept = number(tags::RESCALE_INTERCEPT)?.unwrap_or(0.0);
    let shift = 32 - stored as u32;
    // `to_bytes` gives host order, which is little-endian on every supported target.
    let values = bytes[..count * width]
        .chunks_exact(width)
        .map(|c| {
            let word = c.iter().rev().fold(0u32, |w, &b| w << 8 | u32::from(b));
            let value = if signed {
                f64::from(((word << shift) as i32) >> shift)
            } else {
                f64::from((word << shift) >> shift)
            };
            value * slope + intercept
        })
        .collect();

    let pixel_spacing = floats::<2>(object, tags::PIXEL_SPACING)?
        .or(floats::<2>(object, tags::IMAGER_PIXEL_SPACING)?);
    // Nuclear medicine keeps the geometry of a volume with its detector.
    let detector = match object
        .element_opt(tags::DETECTOR_INFORMATION_SEQUENCE)
        .ok()
        .flatten()
        .and_then(|e| e.items())
    {
        Some([only]) => Some(only),
        _ => None,
    };
    let mut position = floats::<3>(object, tags::IMAGE_POSITION_PATIENT)?;
    let mut orientation = floats::<6>(object, tags::IMAGE_ORIENTATION_PATIENT)?;
    if let Some(detector) = detector {
        if position.is_none() {
            position = floats::<3>(detector, tags::IMAGE_POSITION_PATIENT)?;
        }
        if orientation.is_none() {
            orientation = floats::<6>(detector, tags::IMAGE_ORIENTATION_PATIENT)?;
        }
    }
    let orientation = orientation
        .map(|o| {
            direction_cosines(o).ok_or_else(|| {
                Error::format("ImageOrientationPatient is not two perpendicular unit vectors")
            })
        })
        .transpose()?;
    let between_slices = match dose_step(object, frames, position, orientation)? {
        Some(step) => Some(step),
        None => number(tags::SPACING_BETWEEN_SLICES)?
            .or(number(tags::SLICE_THICKNESS)?.map(f64::abs))
            .filter(|v| *v != 0.0),
    };
    Ok(Slice {
        columns,
        rows,
        frames,
        pixel_spacing: pixel_spacing.unwrap_or([1.0, 1.0]),
        between_slices,
        position: position.unwrap_or([0.0; 3]),
        orientation: orientation.unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        positioned: position.is_some() && orientation.is_some(),
        instance: text(object, tags::INSTANCE_NUMBER)
            .and_then(|v| v.parse().ok())
            .unwrap_or(0),
        values,
        integral: slope.fract() == 0.0 && intercept.fract() == 0.0,
    })
}

/// The unit normal of a slice: row direction cross column direction.
fn normal(o: &[f64; 6]) -> [f64; 3] {
    [
        o[1] * o[5] - o[2] * o[4],
        o[2] * o[3] - o[0] * o[5],
        o[0] * o[4] - o[1] * o[3],
    ]
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The row and column directions as exactly perpendicular unit vectors, which
/// the rounded text of the attribute seldom gives. `None` if they are further
/// from that than rounding explains.
fn direction_cosines(o: [f64; 6]) -> Option<[f64; 6]> {
    let row = [o[0], o[1], o[2]];
    let column = [o[3], o[4], o[5]];
    // Three decimal places can be off by 1.7e-3.
    let near = |value: f64, to: f64| (value - to).abs() <= 2e-3;
    if !(near(dot(&row, &row), 1.0)
        && near(dot(&column, &column), 1.0)
        && near(dot(&row, &column), 0.0))
    {
        return None;
    }
    let unit = |v: [f64; 3]| {
        let length = dot(&v, &v).sqrt();
        v.map(|x| x / length)
    };
    let row = unit(row);
    let along = dot(&row, &column);
    let column = unit(std::array::from_fn(|i| column[i] - along * row[i]));
    Some([row[0], row[1], row[2], column[0], column[1], column[2]])
}

fn build(
    size: &[usize],
    first: &Slice,
    slice_step: f64,
    values: Vec<f64>,
    integral: bool,
) -> Result<AnyImage> {
    let o = &first.orientation;
    // A negative step runs the third axis against the slice normal.
    let n = normal(o).map(|v| v * slice_step.signum());
    // Columns of the matrix: along a row, down a column, through the slices.
    let direction = [o[0], o[3], n[0], o[1], o[4], n[1], o[2], o[5], n[2]];
    let spacing = [
        first.pixel_spacing[1],
        first.pixel_spacing[0],
        slice_step.abs(),
    ];
    let geometry = Geometry::new(size)?
        .with_spacing(&spacing)?
        .with_origin(&first.position)?
        .with_direction(&direction)?;
    let image = Image::new(geometry, values)?;
    let (low, high) = image
        .data()
        .iter()
        .fold((f64::MAX, f64::MIN), |(l, h), &v| (l.min(v), h.max(v)));
    Ok(if !integral {
        image.cast::<f32>().into()
    } else if low >= f64::from(i16::MIN) && high <= f64::from(i16::MAX) {
        image.cast::<i16>().into()
    } else if low >= 0.0 && high <= f64::from(u16::MAX) {
        image.cast::<u16>().into()
    } else {
        image.cast::<i32>().into()
    })
}

/// Reads one DICOM file as a 3D image, with one slice per frame.
///
/// # Errors
///
/// If the file is not DICOM, or uses an unsupported encoding.
pub fn read_file(path: impl AsRef<Path>) -> Result<AnyImage> {
    let mut slice = parse(&open(path.as_ref(), &mut None)?)?;
    let values = std::mem::take(&mut slice.values);
    let mut step = slice.between_slices.unwrap_or(1.0);
    if slice.frames == 1 {
        // One plane has no direction of travel.
        step = step.abs();
    }
    build(
        &[slice.columns, slice.rows, slice.frames],
        &slice,
        step,
        values,
        slice.integral,
    )
}

/// Whether a file has the DICOM preamble.
fn is_dicom(path: &Path) -> bool {
    let mut start = [0u8; 132];
    std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut start))
        .is_ok()
        && &start[128..] == b"DICM"
}

/// Reads the DICOM series in a directory. Files that are not DICOM are
/// ignored. With several series present, `series_uid` chooses one.
///
/// # Errors
///
/// If there is no series, the choice is ambiguous, or the slices do not form
/// an evenly spaced grid.
pub fn read_series(directory: impl AsRef<Path>, series_uid: Option<&str>) -> Result<AnyImage> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(directory.as_ref())?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<_>>()?;
    paths.sort();

    // Slices that cannot be decoded are kept as errors, and reported only if
    // their series is the one wanted.
    let mut series: BTreeMap<String, Vec<Result<Slice>>> = BTreeMap::new();
    for path in paths.iter().filter(|p| p.is_file() && is_dicom(p)) {
        if path.file_name().is_some_and(|n| n == "DICOMDIR") {
            continue;
        }
        let mut compressed_series = None;
        let object = match open(path, &mut compressed_series) {
            Ok(object) => object,
            // A compressed file of a known series matters only to that series.
            Err(e) => {
                let Some(uid) = compressed_series else {
                    return Err(e);
                };
                if series_uid.is_none_or(|wanted| wanted == uid) {
                    series.entry(uid).or_default().push(Err(e));
                }
                continue;
            }
        };
        if is_not_an_image(&object) {
            continue;
        }
        let uid = text(&object, tags::SERIES_INSTANCE_UID).unwrap_or_default();
        if series_uid.is_none_or(|wanted| wanted == uid) {
            series.entry(uid).or_default().push(parse(&object));
        }
    }
    if series.len() > 1 {
        let names: Vec<&str> = series.keys().map(String::as_str).collect();
        return Err(Error::invalid(format!(
            "the directory holds {} series; choose one of {}",
            names.len(),
            names.join(", ")
        )));
    }
    let mut slices = series
        .into_values()
        .next()
        .ok_or_else(|| Error::invalid("no matching DICOM images in the directory"))?
        .into_iter()
        .collect::<Result<Vec<_>>>()?;

    let first = &slices[0];
    let close = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4);
    if slices.iter().any(|s| {
        s.frames != 1
            || s.columns != first.columns
            || s.rows != first.rows
            || !close(&s.pixel_spacing, &first.pixel_spacing)
            || !close(&s.orientation, &first.orientation)
    }) {
        return Err(Error::unsupported(
            "the series mixes sizes, spacings, orientations, or multi-frame files",
        ));
    }

    let axis = normal(&first.orientation);
    let step = if slices.len() == 1 {
        first.between_slices.map_or(1.0, f64::abs)
    } else {
        if !slices.iter().all(|s| s.positioned) {
            return Err(Error::unsupported(
                "slices without position and orientation cannot be ordered safely",
            ));
        }
        slices.sort_by(|a, b| {
            dot(&a.position, &axis)
                .total_cmp(&dot(&b.position, &axis))
                .then(a.instance.cmp(&b.instance))
        });
        let origin = slices[0].position;
        let last = slices[slices.len() - 1].position;
        let step: [f64; 3] =
            std::array::from_fn(|i| (last[i] - origin[i]) / (slices.len() - 1) as f64);
        let length = dot(&step, &step).sqrt();
        if length < 1e-4 {
            return Err(Error::unsupported("the slices share one position"));
        }
        let tolerance = 0.01 * length;
        for (k, slice) in slices.iter().enumerate() {
            let off = (0..3)
                .any(|i| (slice.position[i] - origin[i] - step[i] * k as f64).abs() > tolerance);
            if off {
                return Err(Error::unsupported(
                    "uneven slice spacing: a slice is missing, duplicated, or misplaced",
                ));
            }
        }
        // How far the far end of the stack lies to one side of the slice
        // normal. The slack covers an orientation rounded to three places and
        // positions rounded to a hundredth of a millimetre.
        let span: [f64; 3] = std::array::from_fn(|i| last[i] - origin[i]);
        let along = dot(&span, &axis);
        let aside: [f64; 3] = std::array::from_fn(|i| span[i] - along * axis[i]);
        if dot(&aside, &aside).sqrt() > 2e-3 * dot(&span, &span).sqrt() + 0.01 {
            return Err(Error::unsupported("gantry-tilted (sheared) series"));
        }
        length
    };

    let size = [slices[0].columns, slices[0].rows, slices.len()];
    let integral = slices.iter().all(|s| s.integral);
    let total = (size[0] * size[1])
        .checked_mul(size[2])
        .filter(|&n| n <= PIXEL_LIMIT);
    let mut values =
        Vec::with_capacity(total.ok_or_else(|| Error::unsupported("series is too large"))?);
    for slice in &mut slices {
        values.append(&mut slice.values);
    }
    build(&size, &slices[0], step, values, integral)
}
