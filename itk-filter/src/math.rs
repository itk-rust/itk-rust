//! Pixelwise math, after ITK's `ITKImageIntensity` module.
//!
//! Values are computed in `f64`, as ITK does, and then converted to the output
//! pixel type with [`Pixel::from_f64`]: integer types round to nearest,
//! saturate, and map NaN to 0. ITK instead casts with `static_cast`, which
//! truncates towards zero and, for a value outside the type's range, wraps
//! around or gives a value that depends on the machine. With `f32` or `f64`
//! output the two agree.
//!
//! The functions that take one image are generic over the output type; name it
//! where it cannot be inferred:
//!
//! ```
//! use itk_core::{Geometry, Image};
//!
//! let image = Image::from_fn(Geometry::new(&[4])?, |i| (i[0] * i[0]) as u16)?;
//! let roots: Image<f32> = itk_filter::sqrt(&image);
//! assert_eq!(roots.data(), [0.0, 1.0, 2.0, 3.0]);
//! # Ok::<(), itk_core::Error>(())
//! ```
//!
//! ITK's filters that take a constant instead of a second image are
//! [`Image::map`] here.

use itk_core::{Error, Image, Pixel, PixelType, Result};

use crate::parallel::for_each_chunk;

/// A pixel type that holds integers only.
pub trait IntegerPixel: Pixel {}

/// A floating point pixel type.
pub trait RealPixel: Pixel {}

macro_rules! mark {
    ($trait:ident: $($t:ty),*) => {$(impl $trait for $t {})*};
}
mark!(IntegerPixel: u8, i8, u16, i16, u32, i32);
mark!(RealPixel: f32, f64);

/// The largest finite value of a pixel type.
pub(crate) fn highest<T: Pixel>() -> f64 {
    match T::TYPE {
        PixelType::U8 => f64::from(u8::MAX),
        PixelType::I8 => f64::from(i8::MAX),
        PixelType::U16 => f64::from(u16::MAX),
        PixelType::I16 => f64::from(i16::MAX),
        PixelType::U32 => f64::from(u32::MAX),
        PixelType::I32 => f64::from(i32::MAX),
        PixelType::F32 => f64::from(f32::MAX),
        PixelType::F64 => f64::MAX,
    }
}

/// The most negative finite value of a pixel type.
pub(crate) fn lowest<T: Pixel>() -> f64 {
    match T::TYPE {
        PixelType::U8 | PixelType::U16 | PixelType::U32 => 0.0,
        PixelType::I8 => f64::from(i8::MIN),
        PixelType::I16 => f64::from(i16::MIN),
        PixelType::I32 => f64::from(i32::MIN),
        PixelType::F32 => f64::from(f32::MIN),
        PixelType::F64 => f64::MIN,
    }
}

/// Whether ITK takes a divisor of type `T` to be zero: within a tenth of the
/// type's machine epsilon of it, or exactly zero for an integer type.
pub(crate) fn nearly_zero<T: Pixel>(value: f64) -> bool {
    let epsilon = match T::TYPE {
        PixelType::F32 => f64::from(f32::EPSILON),
        PixelType::F64 => f64::EPSILON,
        _ => 0.0,
    };
    value.abs() <= 0.1 * epsilon
}

/// A new image on the same grid, each pixel computed from the pixel and its
/// position, on all processors.
pub(crate) fn map_at<T: Pixel, U: Pixel>(
    image: &Image<T>,
    f: impl Fn(usize, T) -> U + Sync,
) -> Image<U> {
    let mut out = image.map(|_| U::default());
    let data = image.data();
    for_each_chunk(out.data_mut(), |start, chunk| {
        for (i, (o, &v)) in chunk.iter_mut().zip(&data[start..]).enumerate() {
            *o = f(start + i, v);
        }
    });
    out
}

/// [`map_at`] through `f64`.
fn unary<T: Pixel, U: Pixel>(image: &Image<T>, f: impl Fn(f64) -> f64 + Sync) -> Image<U> {
    map_at(image, |_, v| U::from_f64(f(v.to_f64())))
}

pub(crate) fn check_grid<T: Pixel, U: Pixel>(a: &Image<T>, b: &Image<U>) -> Result<()> {
    if a.geometry().same_grid(b.geometry()) {
        Ok(())
    } else {
        Err(Error::invalid(
            "the images do not occupy the same physical grid; resample one first",
        ))
    }
}

/// Combines two images on the same grid, on all processors.
pub(crate) fn zip<T: Pixel, U: Pixel, V: Pixel>(
    a: &Image<T>,
    b: &Image<U>,
    f: impl Fn(T, U) -> V + Sync,
) -> Result<Image<V>> {
    check_grid(a, b)?;
    let other = b.data();
    Ok(map_at(a, |i, v| f(v, other[i])))
}

macro_rules! unary {
    ($($(#[$doc:meta])* $name:ident = $op:expr;)*) => {$(
        $(#[$doc])*
        #[must_use]
        pub fn $name<T: Pixel, U: Pixel>(image: &Image<T>) -> Image<U> {
            unary(image, $op)
        }
    )*};
}

unary! {
    /// Absolute value (ITK's `AbsImageFilter`). The most negative value of a
    /// signed type saturates; ITK wraps it back to itself.
    abs = f64::abs;
    /// Square (`SquareImageFilter`).
    square = |v| v * v;
    /// Square root (`SqrtImageFilter`). A negative value gives NaN.
    sqrt = f64::sqrt;
    /// `e` raised to the value (`ExpImageFilter`).
    exp = f64::exp;
    /// Natural logarithm (`LogImageFilter`). Zero gives minus infinity, which
    /// an integer type holds as its smallest value.
    log = f64::ln;
    /// Base 10 logarithm (`Log10ImageFilter`). As [`log`] for zero.
    log10 = f64::log10;
    /// Sine of an angle in radians (`SinImageFilter`).
    sin = f64::sin;
    /// Cosine of an angle in radians (`CosImageFilter`).
    cos = f64::cos;
    /// Tangent of an angle in radians (`TanImageFilter`).
    tan = f64::tan;
    /// Arc sine, in radians (`AsinImageFilter`). Outside `-1..=1` gives NaN.
    asin = f64::asin;
    /// Arc cosine, in radians (`AcosImageFilter`). Outside `-1..=1` gives NaN.
    acos = f64::acos;
    /// Arc tangent, in radians (`AtanImageFilter`).
    atan = f64::atan;
    /// `1 / (1 + value)` (`BoundedReciprocalImageFilter`).
    bounded_reciprocal = |v| 1.0 / (1.0 + v);
    /// Rounds to the nearest whole number, a half upwards (`RoundImageFilter`):
    /// -2.5 becomes -2. NaN and infinities pass through. ITK goes through a
    /// machine integer, so that for an `f32` image it turns values of 2^31 and
    /// more, NaN, and infinities into unrelated numbers.
    round = round_half_up;
}

fn round_half_up(value: f64) -> f64 {
    let floor = value.floor();
    if value - floor >= 0.5 {
        floor + 1.0
    } else {
        floor
    }
}

/// `exp(-factor * value)` (`ExpNegativeImageFilter`; its default factor is 1).
#[must_use]
pub fn exp_negative<T: Pixel, U: Pixel>(image: &Image<T>, factor: f64) -> Image<U> {
    unary(image, move |v| (-factor * v).exp())
}

/// 1 where the pixel is zero, otherwise 0 (`NotImageFilter` with its default
/// foreground and background). NaN is not zero.
#[must_use]
pub fn not<T: Pixel>(image: &Image<T>) -> Image<u8> {
    map_at(image, |_, v| u8::from(v.to_f64() == 0.0))
}

macro_rules! binary {
    ($($(#[$doc:meta])* $name:ident = $op:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// If the images do not occupy the same grid.
        pub fn $name<T: Pixel, U: Pixel>(a: &Image<T>, b: &Image<T>) -> Result<Image<U>> {
            let op: fn(f64, f64) -> f64 = $op;
            zip(a, b, |x, y| U::from_f64(op(x.to_f64(), y.to_f64())))
        }
    )*};
}

binary! {
    /// The angle of the point `(b, a)`, in radians in `-pi..=pi`: the arc
    /// tangent of `a / b` (`Atan2ImageFilter`). ITK's
    /// `ComplexToPhaseImageFilter` is `atan2(imaginary, real)`.
    atan2 = f64::atan2;
    /// `sqrt(a*a + b*b)` (`BinaryMagnitudeImageFilter`). ITK's
    /// `ComplexToModulusImageFilter` is this of the real and imaginary parts.
    binary_magnitude = |a, b| (a * a + b * b).sqrt();
    /// `a` raised to the power `b` (`PowImageFilter`).
    pow = f64::powf;
    /// `(a - b)` squared (`SquaredDifferenceImageFilter`).
    squared_difference = |a, b| (a - b) * (a - b);
}

/// `alpha * a + (1 - alpha) * b` (`WeightedAddImageFilter`; ITK gives zero
/// everywhere until `SetAlpha` is called).
///
/// # Errors
///
/// If the images do not occupy the same grid.
pub fn weighted_add<T: Pixel, U: Pixel>(
    a: &Image<T>,
    b: &Image<T>,
    alpha: f64,
) -> Result<Image<U>> {
    let beta = 1.0 - alpha;
    zip(a, b, move |x, y| {
        U::from_f64(x.to_f64() * alpha + y.to_f64() * beta)
    })
}

/// `a + b`, limited to the finite range of the output type
/// (`ConstrainedValueAdditionImageFilter`). As in ITK, NaN becomes the largest
/// value.
///
/// # Errors
///
/// If the images do not occupy the same grid.
pub fn constrained_value_addition<T: Pixel, U: Pixel>(
    a: &Image<T>,
    b: &Image<T>,
) -> Result<Image<U>> {
    let (low, high) = (lowest::<U>(), highest::<U>());
    zip(a, b, move |x, y| {
        let sum = x.to_f64() + y.to_f64();
        U::from_f64(if sum < high { sum.max(low) } else { high })
    })
}

/// `a - b`, limited to the finite range of the output type
/// (`ConstrainedValueDifferenceImageFilter`). As in ITK, NaN becomes the most
/// negative value.
///
/// # Errors
///
/// If the images do not occupy the same grid.
pub fn constrained_value_difference<T: Pixel, U: Pixel>(
    a: &Image<T>,
    b: &Image<T>,
) -> Result<Image<U>> {
    let (low, high) = (lowest::<U>(), highest::<U>());
    zip(a, b, move |x, y| {
        let difference = x.to_f64() - y.to_f64();
        U::from_f64(if difference > low {
            difference.min(high)
        } else {
            low
        })
    })
}

/// `a / b` in the pixel type (`DivideImageFilter`). Integer division truncates
/// towards zero. Where `b` is zero, or for a floating point type within a tenth
/// of machine epsilon of zero, the result is the type's largest value.
///
/// # Errors
///
/// If the images do not occupy the same grid.
pub fn divide<T: Pixel>(a: &Image<T>, b: &Image<T>) -> Result<Image<T>> {
    let integer = !matches!(T::TYPE, PixelType::F32 | PixelType::F64);
    zip(a, b, move |x, y| {
        let (x, y) = (x.to_f64(), y.to_f64());
        T::from_f64(if nearly_zero::<T>(y) {
            highest::<T>()
        } else if integer {
            // Exact: every integer pixel fits in `i64`.
            (x as i64 / y as i64) as f64
        } else {
            x / y
        })
    })
}

/// The remainder of integer division (`ModulusImageFilter`), with the sign of
/// `a`. Where `b` is zero the result is the type's largest value.
///
/// # Errors
///
/// If the images do not occupy the same grid.
pub fn modulus<T: IntegerPixel>(a: &Image<T>, b: &Image<T>) -> Result<Image<T>> {
    zip(a, b, |x, y| {
        let (x, y) = (x.to_f64() as i64, y.to_f64() as i64);
        x.checked_rem(y)
            .map_or_else(|| T::from_f64(highest::<T>()), |r| T::from_f64(r as f64))
    })
}

/// The larger of the two pixels (`MaximumImageFilter`). As in ITK, `b` is
/// taken where either is NaN.
///
/// # Errors
///
/// If the images do not occupy the same grid.
pub fn maximum<T: Pixel>(a: &Image<T>, b: &Image<T>) -> Result<Image<T>> {
    zip(a, b, |x, y| if x > y { x } else { y })
}

/// The smaller of the two pixels (`MinimumImageFilter`). As in ITK, `b` is
/// taken where either is NaN.
///
/// # Errors
///
/// If the images do not occupy the same grid.
pub fn minimum<T: Pixel>(a: &Image<T>, b: &Image<T>) -> Result<Image<T>> {
    zip(a, b, |x, y| if x < y { x } else { y })
}

macro_rules! bitwise {
    ($($(#[$doc:meta])* $name:ident = $op:tt;)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// If the images do not occupy the same grid.
        pub fn $name<T: IntegerPixel>(a: &Image<T>, b: &Image<T>) -> Result<Image<T>> {
            zip(a, b, |x, y| {
                T::from_f64(((x.to_f64() as i64) $op (y.to_f64() as i64)) as f64)
            })
        }
    )*};
}

bitwise! {
    /// Bitwise and (`AndImageFilter`).
    and = &;
    /// Bitwise or (`OrImageFilter`).
    or = |;
    /// Bitwise exclusive or (`XorImageFilter`).
    xor = ^;
}

macro_rules! ternary {
    ($($(#[$doc:meta])* $name:ident = $op:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// If the images do not occupy the same grid.
        pub fn $name<T: Pixel, U: Pixel>(
            a: &Image<T>,
            b: &Image<T>,
            c: &Image<T>,
        ) -> Result<Image<U>> {
            check_grid(a, b)?;
            check_grid(a, c)?;
            let (second, third) = (b.data(), c.data());
            let op: fn(f64, f64, f64) -> f64 = $op;
            Ok(map_at(a, |i, v| {
                U::from_f64(op(v.to_f64(), second[i].to_f64(), third[i].to_f64()))
            }))
        }
    )*};
}

ternary! {
    /// `a + b + c` (`TernaryAddImageFilter`). ITK computes this and the other
    /// ternary filters in the input pixel type rather than in `f64`, so for
    /// `f32` images its last digit can differ.
    ternary_add = |a, b, c| a + b + c;
    /// `sqrt(a*a + b*b + c*c)` (`TernaryMagnitudeImageFilter`).
    ternary_magnitude = |a, b, c| (a * a + b * b + c * c).sqrt();
    /// `a*a + b*b + c*c` (`TernaryMagnitudeSquaredImageFilter`).
    ternary_magnitude_squared = |a, b, c| a * a + b * b + c * c;
}

/// Folds the pixels of any number of images, position by position.
fn fold<T: Pixel, U: Pixel>(
    images: &[&Image<T>],
    start: f64,
    step: impl Fn(f64, f64) -> f64 + Sync,
    finish: impl Fn(f64) -> f64 + Sync,
) -> Result<Image<U>> {
    let Some((first, rest)) = images.split_first() else {
        return Err(Error::invalid("at least one image is needed"));
    };
    for image in rest {
        check_grid(first, image)?;
    }
    Ok(map_at(first, |i, _| {
        let value = images
            .iter()
            .fold(start, |acc, image| step(acc, image.data()[i].to_f64()));
        U::from_f64(finish(value))
    }))
}

/// The sum of any number of images (`NaryAddImageFilter`).
///
/// # Errors
///
/// If there are no images, or they do not occupy the same grid.
pub fn nary_add<T: Pixel, U: Pixel>(images: &[&Image<T>]) -> Result<Image<U>> {
    fold(images, 0.0, |sum, v| sum + v, |sum| sum)
}

/// The largest pixel of any number of images (`NaryMaximumImageFilter`). As in
/// ITK, the search starts at the type's most negative finite value and NaN is
/// passed over.
///
/// # Errors
///
/// If there are no images, or they do not occupy the same grid.
pub fn nary_maximum<T: Pixel>(images: &[&Image<T>]) -> Result<Image<T>> {
    let larger = |best: f64, v: f64| if v > best { v } else { best };
    fold(images, lowest::<T>(), larger, |best| best)
}

/// The length of the vector whose components are the images
/// (`VectorMagnitudeImageFilter`, which takes one image of vector pixels).
///
/// # Errors
///
/// If there are no images, or they do not occupy the same grid.
pub fn vector_magnitude<T: Pixel, U: Pixel>(components: &[&Image<T>]) -> Result<Image<U>> {
    fold(components, 0.0, |sum, v| sum + v * v, f64::sqrt)
}

/// `exp(-length)` of the vectors whose components are the images
/// (`EdgePotentialImageFilter`, which takes one image of gradient vectors).
///
/// # Errors
///
/// If there are no images, or they do not occupy the same grid.
pub fn edge_potential<T: Pixel, U: Pixel>(components: &[&Image<T>]) -> Result<Image<U>> {
    fold(
        components,
        0.0,
        |sum, v| sum + v * v,
        |sum| (-sum.sqrt()).exp(),
    )
}

/// The brightness of colour given as red, green, and blue images:
/// `0.30 r + 0.59 g + 0.11 b` (`RGBToLuminanceImageFilter`, which takes one
/// image of colour pixels). ITK truncates the result, and its floating point
/// rounding puts some exact whole values one below.
///
/// # Errors
///
/// If the images do not occupy the same grid.
pub fn rgb_to_luminance<T: Pixel, U: Pixel>(
    red: &Image<T>,
    green: &Image<T>,
    blue: &Image<T>,
) -> Result<Image<U>> {
    check_grid(red, green)?;
    check_grid(red, blue)?;
    let (green, blue) = (green.data(), blue.data());
    Ok(map_at(red, |i, v| {
        // Whole weights, so that a whole result is exact.
        U::from_f64(
            (30.0 * v.to_f64() + 59.0 * green[i].to_f64() + 11.0 * blue[i].to_f64()) / 100.0,
        )
    }))
}
