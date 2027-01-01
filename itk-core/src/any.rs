use crate::{Geometry, Image, Pixel, PixelType};

/// An image whose pixel type is known only at run time, as when read from a file.
#[derive(Clone, Debug, PartialEq)]
pub enum AnyImage {
    /// `u8` pixels.
    U8(Image<u8>),
    /// `i8` pixels.
    I8(Image<i8>),
    /// `u16` pixels.
    U16(Image<u16>),
    /// `i16` pixels.
    I16(Image<i16>),
    /// `u32` pixels.
    U32(Image<u32>),
    /// `i32` pixels.
    I32(Image<i32>),
    /// `f32` pixels.
    F32(Image<f32>),
    /// `f64` pixels.
    F64(Image<f64>),
}

/// Runs an expression with `$image` bound to the typed image inside an
/// [`AnyImage`].
#[macro_export]
macro_rules! with_image {
    ($any:expr, $image:ident => $body:expr) => {
        match $any {
            $crate::AnyImage::U8($image) => $body,
            $crate::AnyImage::I8($image) => $body,
            $crate::AnyImage::U16($image) => $body,
            $crate::AnyImage::I16($image) => $body,
            $crate::AnyImage::U32($image) => $body,
            $crate::AnyImage::I32($image) => $body,
            $crate::AnyImage::F32($image) => $body,
            $crate::AnyImage::F64($image) => $body,
        }
    };
}

impl AnyImage {
    /// The run time pixel type.
    #[must_use]
    pub fn pixel_type(&self) -> PixelType {
        fn of<T: Pixel>(_: &Image<T>) -> PixelType {
            T::TYPE
        }
        with_image!(self, i => of(i))
    }

    /// Where the pixels are.
    #[must_use]
    pub fn geometry(&self) -> &Geometry {
        with_image!(self, i => i.geometry())
    }

    /// A copy converted to pixel type `T`.
    #[must_use]
    pub fn cast<T: Pixel>(&self) -> Image<T> {
        with_image!(self, i => i.cast())
    }

    /// A copy converted to a run time pixel type.
    #[must_use]
    pub fn cast_to(&self, pixel_type: PixelType) -> AnyImage {
        match pixel_type {
            PixelType::U8 => Self::U8(self.cast()),
            PixelType::I8 => Self::I8(self.cast()),
            PixelType::U16 => Self::U16(self.cast()),
            PixelType::I16 => Self::I16(self.cast()),
            PixelType::U32 => Self::U32(self.cast()),
            PixelType::I32 => Self::I32(self.cast()),
            PixelType::F32 => Self::F32(self.cast()),
            PixelType::F64 => Self::F64(self.cast()),
        }
    }
}

macro_rules! from {
    ($($t:ty => $v:ident),*) => {$(
        impl From<Image<$t>> for AnyImage {
            fn from(image: Image<$t>) -> Self {
                Self::$v(image)
            }
        }
    )*};
}
from!(u8 => U8, i8 => I8, u16 => U16, i16 => I16, u32 => U32, i32 => I32, f32 => F32, f64 => F64);
