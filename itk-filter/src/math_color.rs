//! Colour from scalar images, after ITK's `ITKColormap` and `ITKImageFusion`
//! modules.
//!
//! [`Image`] holds scalar pixels, so a colour image is three `u8` images: red,
//! green, and blue. Colour components are rounded to nearest; ITK truncates
//! them, so a component can be one more here than there.

use itk_core::{Error, Image, Pixel, Result};

use crate::math::map_at;

/// The colour maps of ITK's `ScalarToRGBColormapImageFilter`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colormap {
    /// Black to red.
    Red,
    /// Black to green.
    Green,
    /// Black to blue.
    Blue,
    /// Black to white.
    Grey,
    /// Black through red and yellow to white.
    Hot,
    /// Cyan to magenta.
    Cool,
    /// Magenta to yellow.
    Spring,
    /// Green to yellow.
    Summer,
    /// Red to yellow.
    Autumn,
    /// Blue to green.
    Winter,
    /// Black to copper.
    Copper,
    /// Dark blue through cyan and yellow to dark red.
    Jet,
    /// Once around the hues, red to red.
    Hsv,
    /// Grey, with the bottom of the range blue and the top red.
    OverUnder,
}

impl Colormap {
    /// Every colour map.
    pub const ALL: [Self; 14] = [
        Self::Red,
        Self::Green,
        Self::Blue,
        Self::Grey,
        Self::Hot,
        Self::Cool,
        Self::Spring,
        Self::Summer,
        Self::Autumn,
        Self::Winter,
        Self::Copper,
        Self::Jet,
        Self::Hsv,
        Self::OverUnder,
    ];

    /// Red, green, and blue, each nominally `0..=1`, for `t` in `0..=1`.
    fn components(self, t: f64) -> [f64; 3] {
        match self {
            Self::Red => [t, 0.0, 0.0],
            Self::Green => [0.0, t, 0.0],
            Self::Blue => [0.0, 0.0, t],
            Self::Grey => [t, t, t],
            Self::Hot => [
                63.0 / 26.0 * t - 1.0 / 13.0,
                63.0 / 26.0 * t - 11.0 / 13.0,
                4.5 * t - 3.5,
            ],
            Self::Cool => [t, 1.0 - t, 1.0],
            Self::Spring => [1.0, t, 1.0 - t],
            Self::Summer => [t, 0.5 * t + 0.5, 0.4],
            Self::Autumn => [1.0, t, 0.0],
            Self::Winter => [0.0, t, 1.0 - 0.5 * t],
            Self::Copper => [1.2 * t, 0.8 * t, 0.5 * t],
            Self::Jet => [0.7460, 0.492, 0.2385].map(|c| 1.5 - (3.95 * (t - c)).abs()),
            Self::Hsv => [
                (5.0 * (t - 0.5)).abs() - 5.0 / 6.0,
                11.0 / 6.0 - (5.0 * (t - 11.0 / 30.0)).abs(),
                11.0 / 6.0 - (5.0 * (t - 19.0 / 30.0)).abs(),
            ],
            Self::OverUnder => {
                if t == 0.0 {
                    [0.0, 0.0, 1.0]
                } else if t == 1.0 {
                    [1.0, 0.0, 0.0]
                } else {
                    [t, t, t]
                }
            }
        }
    }
}

/// Colours a scalar image (`ScalarToRGBColormapImageFilter`), returning red,
/// green, and blue.
///
/// `range` is the pair of values mapped to the two ends of the map, with values
/// outside it saturating. `None` takes the image's smallest and largest finite
/// values, as ITK does by default; ITK includes infinities, which leaves the
/// whole image black. Where the range is a single value, or a pixel is NaN, the
/// components that depend on the value are 0, as in ITK. For ITK's
/// `UseInputImageExtremaForScalingOff` on an integer image, pass the type's
/// limits.
///
/// # Errors
///
/// If a given range is empty or not finite.
pub fn scalar_to_rgb_colormap<T: Pixel>(
    image: &Image<T>,
    colormap: Colormap,
    range: Option<(f64, f64)>,
) -> Result<[Image<u8>; 3]> {
    let (low, high) = match range {
        Some((low, high)) => {
            if !(low < high && (high - low).is_finite()) {
                return Err(Error::invalid(format!(
                    "colour range {low}..{high} is empty"
                )));
            }
            (low, high)
        }
        None => image
            .data()
            .iter()
            .map(|v| v.to_f64())
            .filter(|v| v.is_finite())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), v| {
                (low.min(v), high.max(v))
            }),
    };
    Ok([0, 1, 2].map(|channel| {
        map_at(image, move |_, v| {
            let t = ((v.to_f64() - low) / (high - low)).clamp(0.0, 1.0);
            u8::from_f64(colormap.components(t)[channel].clamp(0.0, 1.0) * 255.0)
        })
    }))
}
