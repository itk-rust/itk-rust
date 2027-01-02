//! NIfTI-1 single files (`.nii`, `.nii.gz`). Header and image pairs, which share
//! the header, are in `formats::nifti_pair`.
//!
//! NIfTI stores RAS coordinates; images in memory are LPS, so the first two
//! physical components change sign on the way in and out.

use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::path::Path;

use flate2::{Compression as Level, read::MultiGzDecoder, write::GzEncoder};
use itk_core::{AnyImage, Error, Geometry, Pixel, PixelType, Result};

use crate::raw::{self, Compression};

const CODES: [(i16, PixelType); 8] = [
    (2, PixelType::U8),
    (4, PixelType::I16),
    (8, PixelType::I32),
    (16, PixelType::F32),
    (64, PixelType::F64),
    (256, PixelType::I8),
    (512, PixelType::U16),
    (768, PixelType::U32),
];

pub(crate) struct Header {
    bytes: [u8; 348],
    big_endian: bool,
}

impl Header {
    fn get<T: Pixel>(&self, at: usize) -> T {
        T::read_bytes(&self.bytes[at..at + T::TYPE.size()], self.big_endian)
    }

    fn short(&self, at: usize) -> i16 {
        self.get(at)
    }

    fn float(&self, at: usize) -> f64 {
        self.get::<f32>(at).into()
    }

    fn floats<const N: usize>(&self, at: usize) -> [f64; N] {
        std::array::from_fn(|i| self.float(at + 4 * i))
    }

    /// Where the pixels start, if that is in `range`.
    pub(crate) fn offset(&self, range: std::ops::RangeInclusive<f64>) -> Result<u64> {
        let offset = self.float(108);
        if range.contains(&offset) {
            Ok(offset as u64)
        } else {
            Err(Error::format("NIfTI vox_offset"))
        }
    }

    pub(crate) fn magic(&self) -> &[u8] {
        &self.bytes[344..348]
    }
}

type Rotation = [[f64; 3]; 3];

/// The RAS direction (columns scaled by spacing) and origin.
fn placement(header: &Header, spacing: &[f64; 3]) -> (Rotation, [f64; 3]) {
    let sform_code = header.short(254);
    let qform_code = header.short(252);
    if sform_code > 0 {
        let rows: [[f64; 4]; 3] = std::array::from_fn(|r| header.floats(280 + 16 * r));
        let matrix = std::array::from_fn(|r| std::array::from_fn(|c| rows[r][c]));
        (matrix, std::array::from_fn(|r| rows[r][3]))
    } else if qform_code > 0 {
        let [mut b, mut c, mut d] = header.floats::<3>(256);
        let mut a = 1.0 - (b * b + c * c + d * d);
        if a < 1e-7 {
            let norm = (b * b + c * c + d * d).sqrt();
            b /= norm;
            c /= norm;
            d /= norm;
            a = 0.0;
        } else {
            a = a.sqrt();
        }
        let qfac = if header.float(76) < 0.0 { -1.0 } else { 1.0 };
        let r = [
            [
                a * a + b * b - c * c - d * d,
                2.0 * (b * c - a * d),
                2.0 * (b * d + a * c),
            ],
            [
                2.0 * (b * c + a * d),
                a * a + c * c - b * b - d * d,
                2.0 * (c * d - a * b),
            ],
            [
                2.0 * (b * d - a * c),
                2.0 * (c * d + a * b),
                a * a + d * d - c * c - b * b,
            ],
        ];
        let scale = [spacing[0], spacing[1], spacing[2] * qfac];
        let matrix = std::array::from_fn(|i| std::array::from_fn(|j| r[i][j] * scale[j]));
        (matrix, header.floats(268))
    } else {
        // No orientation recorded: index axes are taken to be RAS axes.
        let matrix =
            std::array::from_fn(|i| std::array::from_fn(|j| if i == j { spacing[i] } else { 0.0 }));
        (matrix, [0.0; 3])
    }
}

pub fn read(path: &Path) -> Result<AnyImage> {
    let file = BufReader::new(File::open(path)?);
    let gzipped = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));
    let mut reader: Box<dyn Read> = if gzipped {
        Box::new(MultiGzDecoder::new(file))
    } else {
        Box::new(file)
    };
    let header = read_header(&mut reader)?;
    if header.magic() != b"n+1\0" {
        return Err(Error::unsupported(
            "not a single-file NIfTI-1 (magic n+1); name a pair .hdr or .img",
        ));
    }
    let skip = header.offset(352.0..=16_777_216.0)? - 348;
    pixels(&header, reader, skip)
}

/// The 348 bytes both kinds of NIfTI-1 file start with.
pub(crate) fn read_header(reader: &mut impl Read) -> Result<Header> {
    let mut bytes = [0u8; 348];
    reader.read_exact(&mut bytes)?;
    let size_field: [u8; 4] = std::array::from_fn(|i| bytes[i]);
    let big_endian = match (
        i32::from_le_bytes(size_field),
        i32::from_be_bytes(size_field),
    ) {
        (348, _) => false,
        (_, 348) => true,
        _ => return Err(Error::format("not a NIfTI-1 file")),
    };
    Ok(Header { bytes, big_endian })
}

/// The image a header describes, its pixels read after `skip` bytes.
pub(crate) fn pixels(header: &Header, mut reader: impl Read, skip: u64) -> Result<AnyImage> {
    let big_endian = header.big_endian;
    let dim: [i16; 8] = std::array::from_fn(|i| header.short(40 + 2 * i));
    let mut ndim = usize::try_from(dim[0])
        .ok()
        .filter(|n| (1..=7).contains(n))
        .ok_or_else(|| Error::format("NIfTI dim[0]"))?;
    while ndim > 4 && dim[ndim] == 1 {
        ndim -= 1;
    }
    if ndim > 4 {
        return Err(Error::unsupported("NIfTI vector images"));
    }
    let size = dim[1..=ndim]
        .iter()
        .map(|&d| usize::try_from(d).map_err(|_| Error::format("negative NIfTI size")))
        .collect::<Result<Vec<_>>>()?;

    let code = header.short(70);
    let pixel_type = CODES
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, t)| *t)
        .ok_or_else(|| Error::unsupported(format!("NIfTI datatype {code}")))?;

    // Spatial units to millimetres.
    let unit = match header.bytes[123] & 7 {
        1 => 1000.0,
        3 => 0.001,
        _ => 1.0,
    };
    // Time units to seconds, the unit written.
    let time = match header.bytes[123] & 0x38 {
        16 => 0.001,
        24 => 0.000_001,
        _ => 1.0,
    };
    let pixdim = |a: usize| {
        let v = header.float(76 + 4 * (a + 1)).abs();
        let unit = if a == 3 { time } else { 1.0 };
        if v.is_finite() && v > 0.0 {
            v * unit
        } else {
            1.0
        }
    };
    let spacing3: [f64; 3] = std::array::from_fn(pixdim);
    let (matrix, origin) = placement(header, &spacing3);
    // RAS to LPS, and to millimetres.
    let sign = [-1.0, -1.0, 1.0];
    let m: Rotation =
        std::array::from_fn(|r| std::array::from_fn(|c| sign[r] * unit * matrix[r][c]));
    let o: [f64; 3] = std::array::from_fn(|r| sign[r] * unit * origin[r]);
    let norm: [f64; 3] =
        std::array::from_fn(|c| (0..3).map(|r| m[r][c].powi(2)).sum::<f64>().sqrt());
    if norm.iter().any(|&n| !(n.is_finite() && n > 0.0)) {
        return Err(Error::format("NIfTI orientation matrix is degenerate"));
    }

    // A 1D or 2D image tilted out of its axes keeps its geometry as a 3D slab.
    let mut size = size;
    let tilted = ndim < 3
        && (ndim..3)
            .any(|r| o[r].abs() > 1e-6 || (0..ndim).any(|c| m[r][c].abs() > 1e-6 * norm[c]));
    if tilted {
        size.resize(3, 1);
        ndim = 3;
    }

    let spatial = ndim.min(3);
    let mut spacing = vec![1.0; ndim];
    let mut position = vec![0.0; ndim];
    let mut direction = vec![0.0; ndim * ndim];
    for c in 0..spatial {
        spacing[c] = norm[c];
        position[c] = o[c];
        for r in 0..spatial {
            direction[r * ndim + c] = m[r][c] / norm[c];
        }
    }
    if ndim == 4 {
        spacing[3] = pixdim(3);
        position[3] = header.float(136) * time;
        direction[15] = 1.0;
    }
    let geometry = Geometry::new(&size)?
        .with_spacing(&spacing)?
        .with_origin(&position)?
        .with_direction(&direction)?;

    std::io::copy(&mut (&mut reader).take(skip), &mut std::io::sink())?;
    let image = raw::read_pixels(reader, Compression::None, pixel_type, big_endian, geometry)?;

    let (slope, intercept) = (header.float(112), header.float(116));
    if slope.is_finite()
        && intercept.is_finite()
        && slope != 0.0
        && (slope, intercept) != (1.0, 0.0)
    {
        let wide = matches!(pixel_type, PixelType::I32 | PixelType::U32 | PixelType::F64);
        let scaled = image.cast::<f64>().map(|v| v * slope + intercept);
        return Ok(if wide {
            scaled.into()
        } else {
            scaled.cast::<f32>().into()
        });
    }
    Ok(image)
}

/// The quaternion (b, c, d) and qfac of a rotation, as the NIfTI-1 reference
/// library computes them.
fn quaternion(mut r: Rotation) -> ([f64; 3], f64) {
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    let qfac = if det < 0.0 { -1.0 } else { 1.0 };
    for row in &mut r {
        row[2] *= qfac;
    }
    let trace = 1.0 + r[0][0] + r[1][1] + r[2][2];
    let (a, b, c, d) = if trace > 0.5 {
        let a = 0.5 * trace.sqrt();
        (
            a,
            0.25 * (r[2][1] - r[1][2]) / a,
            0.25 * (r[0][2] - r[2][0]) / a,
            0.25 * (r[1][0] - r[0][1]) / a,
        )
    } else {
        let x = 1.0 + r[0][0] - (r[1][1] + r[2][2]);
        let y = 1.0 + r[1][1] - (r[0][0] + r[2][2]);
        let z = 1.0 + r[2][2] - (r[0][0] + r[1][1]);
        if x > 1.0 {
            let b = 0.5 * x.sqrt();
            (
                0.25 * (r[2][1] - r[1][2]) / b,
                b,
                0.25 * (r[0][1] + r[1][0]) / b,
                0.25 * (r[0][2] + r[2][0]) / b,
            )
        } else if y > 1.0 {
            let c = 0.5 * y.sqrt();
            (
                0.25 * (r[0][2] - r[2][0]) / c,
                0.25 * (r[0][1] + r[1][0]) / c,
                c,
                0.25 * (r[1][2] + r[2][1]) / c,
            )
        } else {
            let d = 0.5 * z.sqrt();
            (
                0.25 * (r[1][0] - r[0][1]) / d,
                0.25 * (r[0][2] + r[2][0]) / d,
                0.25 * (r[1][2] + r[2][1]) / d,
                d,
            )
        }
    };
    let sign = if a < 0.0 { -1.0 } else { 1.0 };
    ([sign * b, sign * c, sign * d], qfac)
}

pub fn write(path: &Path, image: &AnyImage) -> Result<()> {
    let header = header_of(image)?;
    let payload = raw::encode(image);
    let gzipped = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"));
    raw::write_atomically(path, |w| write_parts(w, gzipped, &[&header, &payload]))
}

/// Writes byte strings one after another, gzipped if asked.
pub(crate) fn write_parts(w: &mut impl Write, gzipped: bool, parts: &[&[u8]]) -> Result<()> {
    if gzipped {
        let mut encoder = GzEncoder::new(w, Level::default());
        for part in parts {
            encoder.write_all(part)?;
        }
        encoder.finish()?;
    } else {
        for part in parts {
            w.write_all(part)?;
        }
    }
    Ok(())
}

/// The header of an image, with the four bytes that say there are no
/// extensions, as a single file holds it.
pub(crate) fn header_of(image: &AnyImage) -> Result<[u8; 352]> {
    let geometry = image.geometry();
    let n = geometry.ndim();
    let code = CODES
        .iter()
        .find(|(_, t)| *t == image.pixel_type())
        .map(|(c, _)| *c)
        .ok_or_else(|| Error::unsupported("pixel type"))?;
    let mut header = [0u8; 352];
    let mut put = |at: usize, bytes: &[u8]| header[at..at + bytes.len()].copy_from_slice(bytes);
    let short = |v: usize| {
        i16::try_from(v)
            .map(i16::to_le_bytes)
            .map_err(|_| Error::unsupported("NIfTI-1 axes are limited to 32767"))
    };

    put(0, &348i32.to_le_bytes());
    put(40, &short(n)?);
    for a in 0..7 {
        let size = geometry.size().get(a).copied().unwrap_or(1);
        put(42 + 2 * a, &short(size)?);
    }
    put(70, &code.to_le_bytes());
    put(72, &short(8 * image.pixel_type().size())?);
    put(108, &352f32.to_le_bytes());
    put(112, &1f32.to_le_bytes());
    // Millimetres and seconds.
    put(123, &[2 | 8]);
    put(148, b"ITK for Rust");

    let spatial = n.min(3);
    let sign = [-1.0, -1.0, 1.0];
    let mut rotation: Rotation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (r, row) in rotation.iter_mut().enumerate() {
        for (c, value) in row.iter_mut().enumerate() {
            if r < spatial && c < spatial {
                *value = geometry.direction_at(r, c);
            }
            *value *= sign[r];
        }
    }
    if n == 4
        && (0..3).any(|i| geometry.direction_at(3, i) != 0.0 || geometry.direction_at(i, 3) != 0.0)
    {
        return Err(Error::unsupported("NIfTI cannot rotate the fourth axis"));
    }
    let spacing: [f64; 3] =
        std::array::from_fn(|a| geometry.spacing().get(a).copied().unwrap_or(1.0));
    let origin: [f64; 3] =
        std::array::from_fn(|a| sign[a] * geometry.origin().get(a).copied().unwrap_or(0.0));

    // Single precision holds less than an image can.
    let fits = (0..3).all(|a| {
        (spacing[a] as f32).is_normal()
            && (origin[a] as f32).is_finite()
            && (0..3).all(|r| ((rotation[r][a] * spacing[a]) as f32).is_finite())
    }) && (n < 4
        || ((geometry.spacing()[3] as f32).is_normal()
            && (geometry.origin()[3] as f32).is_finite()));
    if !fits {
        return Err(Error::unsupported(
            "NIfTI-1 stores geometry in single precision, which cannot hold this image's",
        ));
    }

    // A quaternion only describes rotations; a sheared grid relies on the sform.
    let orthonormal = (0..3).all(|a| {
        (0..3).all(|b| {
            let dot: f64 = (0..3).map(|r| rotation[r][a] * rotation[r][b]).sum();
            (dot - if a == b { 1.0 } else { 0.0 }).abs() < 1e-4
        })
    });
    let (quatern, qfac) = quaternion(rotation);
    put(76, &(qfac as f32).to_le_bytes());
    // pixdim must agree with the sform column lengths, even for unused axes.
    for a in 0..n.max(3) {
        let v = geometry.spacing().get(a).copied().unwrap_or(1.0);
        put(80 + 4 * a, &(v as f32).to_le_bytes());
    }
    if n == 4 {
        put(136, &(geometry.origin()[3] as f32).to_le_bytes());
    }
    put(252, &i16::from(orthonormal).to_le_bytes());
    put(254, &1i16.to_le_bytes());
    for a in 0..3 {
        put(256 + 4 * a, &(quatern[a] as f32).to_le_bytes());
        put(268 + 4 * a, &(origin[a] as f32).to_le_bytes());
        for c in 0..3 {
            let v = rotation[a][c] * spacing[c];
            put(280 + 16 * a + 4 * c, &(v as f32).to_le_bytes());
        }
        put(280 + 16 * a + 12, &(origin[a] as f32).to_le_bytes());
    }
    put(344, b"n+1\0");
    Ok(header)
}
