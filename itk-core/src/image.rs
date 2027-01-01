use crate::{Error, Geometry, MAX_DIM, Pixel, Result};

/// An N-dimensional scalar image: a [`Geometry`] and its pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct Image<T: Pixel> {
    geometry: Geometry,
    data: Vec<T>,
}

impl<T: Pixel> Image<T> {
    /// An image over existing pixels, index 0 varying fastest.
    ///
    /// # Errors
    ///
    /// If the number of pixels does not match the geometry.
    pub fn new(geometry: Geometry, data: Vec<T>) -> Result<Self> {
        if data.len() != geometry.len() {
            return Err(Error::invalid(format!(
                "{} pixels for size {:?}",
                data.len(),
                geometry.size()
            )));
        }
        Ok(Self { geometry, data })
    }

    /// An image with every pixel set to `value`.
    ///
    /// # Errors
    ///
    /// If the memory cannot be allocated.
    pub fn filled(geometry: Geometry, value: T) -> Result<Self> {
        let mut data = reserve(geometry.len())?;
        data.resize(geometry.len(), value);
        Ok(Self { geometry, data })
    }

    /// An image computed from each pixel's index.
    ///
    /// # Errors
    ///
    /// If the memory cannot be allocated.
    pub fn from_fn(geometry: Geometry, mut f: impl FnMut([usize; MAX_DIM]) -> T) -> Result<Self> {
        let mut data = reserve(geometry.len())?;
        data.extend((0..geometry.len()).map(|o| f(geometry.index_of(o))));
        Ok(Self { geometry, data })
    }

    /// Where the pixels are.
    #[must_use]
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    /// The pixels.
    #[must_use]
    pub fn data(&self) -> &[T] {
        &self.data
    }

    /// The pixels, mutably.
    pub fn data_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Takes the pixel buffer.
    #[must_use]
    pub fn into_data(self) -> Vec<T> {
        self.data
    }

    /// The pixel at an index, or `None` if the index is outside the image.
    #[must_use]
    pub fn get(&self, index: &[usize]) -> Option<T> {
        self.geometry.offset(index).map(|o| self.data[o])
    }

    /// Sets the pixel at an index.
    ///
    /// # Errors
    ///
    /// If the index is outside the image.
    pub fn set(&mut self, index: &[usize], value: T) -> Result<()> {
        let offset = self.geometry.offset(index).ok_or_else(|| {
            Error::invalid(format!(
                "index {index:?} is outside size {:?}",
                self.geometry.size()
            ))
        })?;
        self.data[offset] = value;
        Ok(())
    }

    /// A new image on the same grid with each pixel transformed.
    #[must_use]
    pub fn map<U: Pixel>(&self, f: impl FnMut(T) -> U) -> Image<U> {
        Image {
            geometry: self.geometry.clone(),
            data: self.data.iter().copied().map(f).collect(),
        }
    }

    /// Converts the pixel type, rounding and saturating for integer targets.
    #[must_use]
    pub fn cast<U: Pixel>(&self) -> Image<U> {
        self.map(|v| U::from_f64(v.to_f64()))
    }

    /// Combines two images that occupy the same grid, pixel by pixel.
    ///
    /// # Errors
    ///
    /// If the images differ in size, spacing, origin, or direction.
    pub fn zip_map<U: Pixel, V: Pixel>(
        &self,
        other: &Image<U>,
        mut f: impl FnMut(T, U) -> V,
    ) -> Result<Image<V>> {
        if !self.geometry.same_grid(&other.geometry) {
            return Err(Error::invalid(
                "the two images do not occupy the same physical grid; resample one first",
            ));
        }
        Ok(Image {
            geometry: self.geometry.clone(),
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(&a, &b)| f(a, b))
                .collect(),
        })
    }
}

/// An empty vector with room for `len` items, failing instead of aborting.
fn reserve<T>(len: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| Error::invalid(format!("cannot allocate {len} pixels")))?;
    Ok(data)
}
