use std::fmt;
use std::str::FromStr;

use crate::Error;

/// The scalar types an image can hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelType {
    /// Unsigned 8-bit integer.
    U8,
    /// Signed 8-bit integer.
    I8,
    /// Unsigned 16-bit integer.
    U16,
    /// Signed 16-bit integer.
    I16,
    /// Unsigned 32-bit integer.
    U32,
    /// Signed 32-bit integer.
    I32,
    /// 32-bit floating point.
    F32,
    /// 64-bit floating point.
    F64,
}

impl PixelType {
    /// The number of bytes one pixel takes.
    #[must_use]
    pub const fn size(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    /// The short name, such as `i16`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::I8 => "i8",
            Self::U16 => "u16",
            Self::I16 => "i16",
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }
}

impl fmt::Display for PixelType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for PixelType {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Error> {
        [
            Self::U8,
            Self::I8,
            Self::U16,
            Self::I16,
            Self::U32,
            Self::I32,
            Self::F32,
            Self::F64,
        ]
        .into_iter()
        .find(|t| t.name() == s)
        .ok_or_else(|| {
            Error::invalid(format!(
                "unknown pixel type {s:?}; use u8, i8, u16, i16, u32, i32, f32, or f64"
            ))
        })
    }
}

/// A scalar pixel value.
pub trait Pixel: Copy + Default + PartialOrd + fmt::Debug + Send + Sync + 'static {
    /// The runtime tag of this type.
    const TYPE: PixelType;
    /// The value as `f64`, without loss for every supported type.
    fn to_f64(self) -> f64;
    /// Converts from `f64`. Integer types round to nearest and saturate at
    /// their limits, and map NaN to zero.
    fn from_f64(value: f64) -> Self;
    /// Appends the little-endian bytes of the value.
    fn write_le(self, out: &mut Vec<u8>);
    /// Reads a value from exactly `TYPE.size()` bytes.
    fn read_bytes(bytes: &[u8], big_endian: bool) -> Self;
}

macro_rules! pixel {
    ($t:ty, $tag:ident, $from:expr) => {
        impl Pixel for $t {
            const TYPE: PixelType = PixelType::$tag;

            fn to_f64(self) -> f64 {
                f64::from(self)
            }

            fn from_f64(value: f64) -> Self {
                let convert: fn(f64) -> $t = $from;
                convert(value)
            }

            fn write_le(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }

            fn read_bytes(bytes: &[u8], big_endian: bool) -> Self {
                let mut array = [0u8; size_of::<$t>()];
                array.copy_from_slice(bytes);
                if big_endian {
                    <$t>::from_be_bytes(array)
                } else {
                    <$t>::from_le_bytes(array)
                }
            }
        }
    };
}

// `as` from f64 to an integer saturates and maps NaN to zero.
pixel!(u8, U8, |v| v.round() as u8);
pixel!(i8, I8, |v| v.round() as i8);
pixel!(u16, U16, |v| v.round() as u16);
pixel!(i16, I16, |v| v.round() as i16);
pixel!(u32, U32, |v| v.round() as u32);
pixel!(i32, I32, |v| v.round() as i32);
pixel!(f32, F32, |v| v as f32);
pixel!(f64, F64, |v| v);
