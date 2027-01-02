//! Label map filters: ITK's `ITKImageLabel` module, and the label colouring
//! filters of `ITKImageFusion`.

use itk_core::{Error, Geometry, Image, MAX_DIM, Pixel, PixelType, Result};

use crate::grid_common::{generate, position};

/// Whether any neighbour inside the image satisfies `test`. Neighbours share a
/// face, or with `fully_connected` also an edge or corner.
fn any_neighbor(
    geometry: &Geometry,
    index: [usize; MAX_DIM],
    fully_connected: bool,
    test: impl Fn(usize) -> bool,
) -> bool {
    let size = geometry.size4();
    let strides = geometry.strides();
    let ndim = geometry.ndim();
    // Each base-3 digit of `k` is a step of -1, 0, or 1 along one axis.
    (0..3usize.pow(ndim as u32)).any(|k| {
        let mut rest = k;
        let mut moved = 0;
        let mut at = index;
        for a in 0..ndim {
            let digit = rest % 3;
            rest /= 3;
            if digit != 1 {
                moved += 1;
                let Some(next) = (index[a] + digit).checked_sub(1).filter(|&n| n < size[a]) else {
                    return false;
                };
                at[a] = next;
            }
        }
        moved > 0 && (fully_connected || moved == 1) && test(position(&at, &strides))
    })
}

/// Keeps the border of a binary object, as ITK's `BinaryContourImageFilter`
/// does. A `foreground_value` pixel stays if a neighbour inside the image has
/// another value, and becomes `background_value` otherwise. Other pixels do not
/// change.
///
/// ITK's defaults are face connectivity, the type's largest value as
/// foreground, and 0 as background.
///
/// # Errors
///
/// If the memory cannot be allocated.
pub fn binary_contour<T: Pixel>(
    image: &Image<T>,
    foreground_value: T,
    background_value: T,
    fully_connected: bool,
) -> Result<Image<T>> {
    let g = image.geometry();
    let strides = g.strides();
    let data = image.data();
    generate(g.clone(), |i| {
        let value = data[position(&i, &strides)];
        if value != foreground_value
            || any_neighbor(g, i, fully_connected, |n| data[n] != foreground_value)
        {
            value
        } else {
            background_value
        }
    })
}

/// Keeps the border of every labelled object, as ITK's
/// `LabelContourImageFilter` does. A pixel keeps its label if a neighbour inside
/// the image has another value, and becomes `background_value` otherwise.
///
/// ITK's defaults are face connectivity and a background of 0.
///
/// # Errors
///
/// If the memory cannot be allocated.
pub fn label_contour<T: Pixel>(
    image: &Image<T>,
    background_value: T,
    fully_connected: bool,
) -> Result<Image<T>> {
    let g = image.geometry();
    let strides = g.strides();
    let data = image.data();
    generate(g.clone(), |i| {
        let value = data[position(&i, &strides)];
        if value != background_value && any_neighbor(g, i, fully_connected, |n| data[n] != value) {
            value
        } else {
            background_value
        }
    })
}

/// Replaces labels, as ITK's `ChangeLabelImageFilter` does. Each pixel equal to
/// the first of a pair becomes the second; the changes happen at once, so
/// `(1, 2), (2, 1)` swaps two labels. The last pair for a label wins.
///
/// # Errors
///
/// If the memory cannot be allocated.
pub fn change_label<T: Pixel>(image: &Image<T>, changes: &[(T, T)]) -> Result<Image<T>> {
    let mut sorted: Vec<(T, T)> = changes
        .iter()
        .rev()
        .filter(|(from, _)| from.partial_cmp(from).is_some())
        .copied()
        .collect();
    // A stable sort keeps the later of two pairs first.
    sorted.sort_by(|a, b| a.0.to_f64().total_cmp(&b.0.to_f64()));
    sorted.dedup_by(|later, first| later.0 == first.0);
    let g = image.geometry();
    let data = image.data();
    let strides = g.strides();
    generate(g.clone(), |i| {
        let value = data[position(&i, &strides)];
        let at = sorted.partition_point(|(from, _)| *from < value);
        match sorted.get(at) {
            Some(&(from, to)) if from == value => to,
            _ => value,
        }
    })
}

/// The colours ITK gives to labels, red, green, and blue. Label *n* takes entry
/// `n % 30`.
pub const LABEL_COLORS: [[u8; 3]; 30] = [
    [255, 0, 0],
    [0, 205, 0],
    [0, 0, 255],
    [0, 255, 255],
    [255, 0, 255],
    [255, 127, 0],
    [0, 100, 0],
    [138, 43, 226],
    [139, 35, 35],
    [0, 0, 128],
    [139, 139, 0],
    [255, 62, 150],
    [139, 76, 57],
    [0, 134, 139],
    [205, 104, 57],
    [191, 62, 255],
    [0, 139, 69],
    [199, 21, 133],
    [205, 55, 0],
    [32, 178, 170],
    [106, 90, 205],
    [255, 20, 147],
    [69, 139, 116],
    [72, 118, 255],
    [205, 79, 57],
    [0, 0, 205],
    [139, 34, 82],
    [139, 0, 139],
    [238, 130, 238],
    [139, 0, 0],
];

/// Fails unless the labels can pick a colour.
fn check_labels<L: Pixel>() -> Result<()> {
    if matches!(L::TYPE, PixelType::F32 | PixelType::F64) {
        return Err(Error::invalid("labels must have an integer pixel type"));
    }
    Ok(())
}

fn color_of<L: Pixel>(label: L) -> [u8; 3] {
    // Labels are whole numbers that fit in an i64. A negative one counts as its
    // 64-bit two's complement, as in ITK.
    LABEL_COLORS[((label.to_f64() as i64 as u64) % LABEL_COLORS.len() as u64) as usize]
}

/// Colours a label map, as ITK's `LabelToRGBImageFilter` does. The three images
/// are red, green, and blue; an [`Image`] has no vector pixels. Pixels equal to
/// `background_value` get `background_color`, which ITK makes black.
///
/// # Errors
///
/// If the labels are floating point.
pub fn label_to_rgb<L: Pixel>(
    labels: &Image<L>,
    background_value: L,
    background_color: [u8; 3],
) -> Result<[Image<u8>; 3]> {
    check_labels::<L>()?;
    let channel = |c: usize| {
        let g = labels.geometry();
        let strides = g.strides();
        generate(g.clone(), |i| {
            let label = labels.data()[position(&i, &strides)];
            if label == background_value {
                background_color[c]
            } else {
                color_of(label)[c]
            }
        })
    };
    Ok([channel(0)?, channel(1)?, channel(2)?])
}

/// Blends label colours over a grey image, as ITK's `LabelOverlayImageFilter`
/// does. The three images are red, green, and blue. Each is
/// `(1 - opacity) * grey + opacity * colour`, and just `grey` where the label is
/// `background_value`. ITK's default opacity is 0.5. Results are rounded to
/// nearest, where ITK truncates them.
///
/// # Errors
///
/// If the images do not share a grid, `opacity` is outside 0 to 1, or the
/// labels are floating point.
pub fn label_overlay<L: Pixel>(
    image: &Image<u8>,
    labels: &Image<L>,
    opacity: f64,
    background_value: L,
) -> Result<[Image<u8>; 3]> {
    if !(0.0..=1.0).contains(&opacity) {
        return Err(Error::invalid("opacity must be from 0 to 1"));
    }
    check_labels::<L>()?;
    let channel = |c: usize| {
        image.zip_map(labels, |grey, label| {
            if label == background_value {
                grey
            } else {
                let color = f64::from(color_of(label)[c]);
                u8::from_f64((1.0 - opacity) * f64::from(grey) + opacity * color)
            }
        })
    };
    Ok([channel(0)?, channel(1)?, channel(2)?])
}
