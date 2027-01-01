//! Synthetic medical image phantoms with known ground truth.
//!
//! Every value is made up: no patient data is involved. The same arguments and
//! seed give the same image. The anatomy is a caricature of ellipsoids, meant
//! for exercising software, not for validating clinical algorithms.
//!
//! ```
//! let phantom = itk_fake::head_ct([32, 32, 16], 0.0, 1)?;
//! assert!(phantom.labels.data().iter().any(|&l| l == itk_fake::labels::BRAIN));
//! # Ok::<(), itk_core::Error>(())
//! ```

use itk_core::{Error, Geometry, Image, Result};

/// The most pixels a phantom may have.
const PIXEL_LIMIT: usize = 1 << 31;

fn check_size(geometry: &Geometry) -> Result<()> {
    if geometry.len() > PIXEL_LIMIT {
        return Err(Error::invalid(format!(
            "the phantom would be too large: {} pixels",
            geometry.len()
        )));
    }
    Ok(())
}

/// A seeded pseudo-random generator (SplitMix64). Not for cryptography.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// A generator that repeats for a given seed.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next 64 bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..1`.
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Normally distributed with mean 0 and standard deviation 1.
    pub fn normal(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

/// An image and the label of each of its pixels.
#[derive(Clone, Debug)]
pub struct Phantom {
    /// Intensities; Hounsfield units for the CT phantoms.
    pub image: Image<i16>,
    /// Ground truth; see [`labels`].
    pub labels: Image<u8>,
}

/// Label values used by the phantoms.
pub mod labels {
    /// Anything not listed below.
    pub const BACKGROUND: u8 = 0;
    /// Head: skull.
    pub const SKULL: u8 = 1;
    /// Head: brain.
    pub const BRAIN: u8 = 2;
    /// Head: ventricles.
    pub const VENTRICLE: u8 = 3;
    /// Head: lesion.
    pub const LESION: u8 = 4;
    /// Chest: right lung.
    pub const RIGHT_LUNG: u8 = 1;
    /// Chest: left lung.
    pub const LEFT_LUNG: u8 = 2;
    /// Chest: heart.
    pub const HEART: u8 = 3;
    /// Chest: spine.
    pub const SPINE: u8 = 4;
    /// Chest: lung nodule.
    pub const NODULE: u8 = 5;
}

/// An ellipsoid in coordinates that run from -1 to 1 across the image.
struct Ellipsoid {
    center: [f64; 3],
    radius: [f64; 3],
    value: i16,
    label: u8,
}

const fn ellipsoid(center: [f64; 3], radius: [f64; 3], value: i16, label: u8) -> Ellipsoid {
    Ellipsoid {
        center,
        radius,
        value,
        label,
    }
}

/// A centred grid covering `extent` millimetres.
fn grid(size: &[usize], extent: &[f64]) -> Result<Geometry> {
    let spacing: Vec<f64> = size
        .iter()
        .zip(extent)
        .map(|(&n, e)| e / n.max(1) as f64)
        .collect();
    let origin: Vec<f64> = size
        .iter()
        .zip(&spacing)
        .map(|(&n, s)| -(n.saturating_sub(1) as f64) * s / 2.0)
        .collect();
    let geometry = Geometry::new(size)?
        .with_spacing(&spacing)?
        .with_origin(&origin)?;
    check_size(&geometry)?;
    Ok(geometry)
}

fn normalized(index: usize, n: usize) -> f64 {
    (2.0 * index as f64 + 1.0) / n as f64 - 1.0
}

/// Paints ellipsoids in order, later ones on top, then adds noise.
fn paint(geometry: Geometry, shapes: &[Ellipsoid], noise: f64, seed: u64) -> Result<Phantom> {
    if !(noise >= 0.0 && noise.is_finite()) {
        return Err(Error::invalid("noise must be zero or a positive number"));
    }
    let size = geometry.size4();
    let mut rng = Rng::new(seed);
    let mut image = Image::filled(geometry.clone(), 0i16)?;
    let mut marks = Image::filled(geometry.clone(), labels::BACKGROUND)?;
    for offset in 0..geometry.len() {
        let index = geometry.index_of(offset);
        let p: [f64; 3] = std::array::from_fn(|a| normalized(index[a], size[a]));
        let (mut value, mut label) = (-1000.0, labels::BACKGROUND);
        for shape in shapes {
            let d: f64 = (0..3)
                .map(|a| ((p[a] - shape.center[a]) / shape.radius[a]).powi(2))
                .sum();
            if d <= 1.0 {
                (value, label) = (f64::from(shape.value), shape.label);
            }
        }
        if noise > 0.0 {
            value += noise * rng.normal();
        }
        image.data_mut()[offset] = value.round() as i16;
        marks.data_mut()[offset] = label;
    }
    Ok(Phantom {
        image,
        labels: marks,
    })
}

/// A head CT: scalp, skull, brain, two ventricles, and a lesion. `noise` is a
/// standard deviation in Hounsfield units.
///
/// # Errors
///
/// If the size is empty or more than 2^31 pixels, or the noise is negative or
/// not finite.
pub fn head_ct(size: [usize; 3], noise: f64, seed: u64) -> Result<Phantom> {
    use labels::{BACKGROUND, BRAIN, LESION, SKULL, VENTRICLE};
    let shapes = [
        ellipsoid([0.0, 0.0, 0.0], [0.80, 0.92, 0.95], 40, BACKGROUND),
        ellipsoid([0.0, 0.0, 0.0], [0.74, 0.86, 0.89], 1000, SKULL),
        ellipsoid([0.0, 0.0, 0.0], [0.66, 0.78, 0.81], 35, BRAIN),
        ellipsoid([-0.17, -0.05, 0.05], [0.09, 0.28, 0.18], 10, VENTRICLE),
        ellipsoid([0.17, -0.05, 0.05], [0.09, 0.28, 0.18], 10, VENTRICLE),
        ellipsoid([0.35, 0.30, 0.10], [0.11, 0.11, 0.15], 70, LESION),
    ];
    paint(grid(&size, &[230.0, 230.0, 180.0])?, &shapes, noise, seed)
}

/// A chest CT: body, lungs, heart, spine, and a nodule in the right lung.
/// Patient right is at negative `x` (LPS).
///
/// # Errors
///
/// If the size is empty or more than 2^31 pixels, or the noise is negative or
/// not finite.
pub fn chest_ct(size: [usize; 3], noise: f64, seed: u64) -> Result<Phantom> {
    use labels::{BACKGROUND, HEART, LEFT_LUNG, NODULE, RIGHT_LUNG, SPINE};
    let shapes = [
        // The body runs through every slice: a very long ellipsoid.
        ellipsoid([0.0, 0.0, 0.0], [0.92, 0.68, 20.0], -90, BACKGROUND),
        ellipsoid([0.0, 0.0, 0.0], [0.84, 0.60, 20.0], 40, BACKGROUND),
        ellipsoid([-0.42, -0.05, 0.0], [0.32, 0.42, 0.92], -800, RIGHT_LUNG),
        ellipsoid([0.42, -0.05, 0.0], [0.30, 0.40, 0.90], -800, LEFT_LUNG),
        ellipsoid([0.10, -0.15, -0.15], [0.24, 0.24, 0.45], 45, HEART),
        ellipsoid([0.0, 0.42, 0.0], [0.10, 0.12, 20.0], 700, SPINE),
        ellipsoid([-0.48, 0.02, 0.15], [0.07, 0.09, 0.10], 30, NODULE),
    ];
    paint(grid(&size, &[360.0, 360.0, 300.0])?, &shapes, noise, seed)
}

/// The modified Shepp-Logan head phantom in 2D, with intensities in `0..=1`.
///
/// # Errors
///
/// If the size is empty or more than 2^31 pixels.
pub fn shepp_logan(size: [usize; 2]) -> Result<Image<f32>> {
    // value, x radius, y radius, x centre, y centre, angle in degrees.
    const ELLIPSES: [[f64; 6]; 10] = [
        [1.0, 0.69, 0.92, 0.0, 0.0, 0.0],
        [-0.8, 0.6624, 0.874, 0.0, -0.0184, 0.0],
        [-0.2, 0.11, 0.31, 0.22, 0.0, -18.0],
        [-0.2, 0.16, 0.41, -0.22, 0.0, 18.0],
        [0.1, 0.21, 0.25, 0.0, 0.35, 0.0],
        [0.1, 0.046, 0.046, 0.0, 0.1, 0.0],
        [0.1, 0.046, 0.046, 0.0, -0.1, 0.0],
        [0.1, 0.046, 0.023, -0.08, -0.605, 0.0],
        [0.1, 0.023, 0.023, 0.0, -0.606, 0.0],
        [0.1, 0.023, 0.046, 0.06, -0.605, 0.0],
    ];
    Image::from_fn(grid(&size, &[200.0, 200.0])?, |i| {
        // The published table has y pointing up; image rows run down.
        let (x, y) = (normalized(i[0], size[0]), -normalized(i[1], size[1]));
        let total: f64 = ELLIPSES
            .iter()
            .filter(|[_, a, b, cx, cy, angle]| {
                let (s, c) = angle.to_radians().sin_cos();
                let (dx, dy) = (x - cx, y - cy);
                ((dx * c + dy * s) / a).powi(2) + ((dy * c - dx * s) / b).powi(2) <= 1.0
            })
            .map(|e| e[0])
            .sum();
        total.clamp(0.0, 1.0) as f32
    })
}

/// A sphere (a disc in 2D) of `radius` millimetres at the centre of a grid with
/// 1 mm spacing: `inside` within it and zero outside.
///
/// # Errors
///
/// If the size is empty or more than 2^31 pixels.
pub fn sphere(size: &[usize], radius: f64, inside: i16) -> Result<Image<i16>> {
    let extent: Vec<f64> = size.iter().map(|&n| n as f64).collect();
    let geometry = grid(size, &extent)?;
    let g = geometry.clone();
    Image::from_fn(geometry, |i| {
        let p = g.index_to_point(&i.map(|v| v as f64));
        let d: f64 = p.iter().take(g.ndim()).map(|v| v * v).sum();
        if d <= radius * radius { inside } else { 0 }
    })
}

/// Alternating blocks of `block` pixels with values 0 and 255.
///
/// # Errors
///
/// If the size is empty or more than 2^31 pixels.
pub fn checkerboard(size: &[usize], block: usize) -> Result<Image<u8>> {
    let geometry = Geometry::new(size)?;
    check_size(&geometry)?;
    let block = block.max(1);
    let ndim = geometry.ndim();
    Image::from_fn(geometry, |i| {
        let parity: usize = i.iter().take(ndim).map(|v| v / block).sum();
        if parity % 2 == 0 { 0 } else { 255 }
    })
}
