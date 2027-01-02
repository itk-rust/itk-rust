//! MRC (`.mrc`, `.rec`), the electron microscopy format, as ITK's
//! `MRCImageIO`.

use std::fs::File;
use std::io::{BufReader, Write};
use std::path::Path;

use itk_core::{AnyImage, Error, Geometry, Pixel, PixelType, Result};

use super::{fixed, require_axis_aligned, skip};
use crate::raw::{self, Compression};

const FORMAT: &str = "MRC";
const HEADER: usize = 1024;
/// The largest extended header skipped.
const EXTENDED_LIMIT: i32 = 1 << 26;
/// `IMOD` written as a little-endian integer, at byte 152.
const IMOD_STAMP: i32 = 1_146_047_817;

const MODES: [(i32, PixelType); 4] = [
    (0, PixelType::U8),
    (1, PixelType::I16),
    (2, PixelType::F32),
    (6, PixelType::U16),
];

struct Header {
    bytes: [u8; HEADER],
    big_endian: bool,
}

impl Header {
    fn get<T: Pixel>(&self, at: usize) -> T {
        T::read_bytes(&self.bytes[at..at + T::TYPE.size()], self.big_endian)
    }

    fn int(&self, at: usize) -> i32 {
        self.get(at)
    }

    fn floats(&self, at: usize) -> [f64; 3] {
        std::array::from_fn(|i| self.get::<f32>(at + 4 * i).into())
    }

    /// Whether the size and mode make sense in this byte order.
    fn plausible(&self) -> bool {
        (0..3).all(|i| (1..1 << 24).contains(&self.int(4 * i))) && (0..=127).contains(&self.int(12))
    }
}

pub(crate) fn read(path: &Path) -> Result<AnyImage> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut header = Header {
        bytes: fixed(&mut reader, FORMAT)?,
        big_endian: false,
    };
    // The machine stamp; old files lack it, so then the values decide.
    header.big_endian = match header.bytes[212] {
        0x11 => true,
        0x44 => false,
        _ => !header.plausible(),
    };
    if !header.plausible() {
        return Err(Error::format("not an MRC file"));
    }

    let mut size = [0usize; 3];
    for (axis, value) in size.iter_mut().enumerate() {
        *value = usize::try_from(header.int(4 * axis)).map_err(|_| Error::format("MRC size"))?;
    }
    let pixel_type = match header.int(12) {
        0 => {
            // Mode 0 bytes are unsigned to ITK. Files that say they are signed
            // are believed: IMOD by its flag, others by an MRC2014 version.
            let signed = if header.int(152) == IMOD_STAMP {
                header.int(156) & 1 != 0
            } else {
                matches!(header.int(108), 20140 | 20141)
            };
            if signed { PixelType::I8 } else { PixelType::U8 }
        }
        mode @ (3 | 4 | 16) => {
            return Err(Error::unsupported(format!(
                "multi-component pixels (MRC mode {mode})"
            )));
        }
        mode => MODES
            .iter()
            .find(|(m, _)| *m == mode)
            .map(|(_, t)| *t)
            .ok_or_else(|| Error::unsupported(format!("MRC mode {mode}")))?,
    };

    if (16..28).step_by(4).any(|at| header.int(at) != 0) {
        return Err(Error::unsupported(
            "MRC nxstart, nystart, nzstart; ITK ignores them, which misplaces the map",
        ));
    }
    let axes: [i32; 3] = std::array::from_fn(|i| header.int(64 + 4 * i));
    if axes != [1, 2, 3] {
        return Err(Error::unsupported(format!(
            "MRC axis order {axes:?}; ITK ignores it"
        )));
    }
    if header.floats(52).iter().any(|&a| a != 90.0 && a != 0.0) {
        return Err(Error::unsupported("MRC cell angles other than 90 degrees"));
    }
    let cell = header.floats(40);
    let mut spacing = [1.0; 3];
    for (axis, value) in spacing.iter_mut().enumerate() {
        if cell[axis] != 0.0 {
            let samples = header.int(28 + 4 * axis);
            if samples <= 0 {
                return Err(Error::format("MRC mx, my, mz must be positive"));
            }
            *value = cell[axis] / f64::from(samples);
        }
    }
    let geometry = Geometry::new(&size)?
        .with_spacing(&spacing)?
        .with_origin(&header.floats(196))?;

    let extended = header.int(92);
    if !(0..=EXTENDED_LIMIT).contains(&extended) {
        return Err(Error::format("MRC extended header size"));
    }
    skip(&mut reader, extended.unsigned_abs().into(), FORMAT)?;
    raw::read_pixels(
        reader,
        Compression::None,
        pixel_type,
        header.big_endian,
        geometry,
    )
}

pub(crate) fn write(path: &Path, image: &AnyImage) -> Result<()> {
    let geometry = image.geometry();
    let n = geometry.ndim();
    if !(2..=3).contains(&n) {
        return Err(Error::unsupported("MRC images are 2D or 3D"));
    }
    require_axis_aligned(geometry, FORMAT)?;
    let mode = MODES
        .iter()
        .find(|(_, t)| *t == image.pixel_type())
        .map(|(m, _)| *m)
        .ok_or_else(|| {
            Error::unsupported(format!(
                "MRC holds u8, i16, u16, or f32, not {}",
                image.pixel_type()
            ))
        })?;
    let mut header = [0u8; HEADER];
    let mut put = |at: usize, bytes: [u8; 4]| header[at..at + 4].copy_from_slice(&bytes);
    let size = geometry.size4();
    for (axis, &length) in size.iter().take(3).enumerate() {
        let length = i32::try_from(length)
            .ok()
            .filter(|&l| l < 1 << 24)
            .ok_or_else(|| Error::unsupported("MRC axes are limited to 16777215"))?;
        put(4 * axis, length.to_le_bytes());
        put(28 + 4 * axis, length.to_le_bytes());
        let spacing = geometry.spacing().get(axis).copied().unwrap_or(1.0);
        put(
            40 + 4 * axis,
            ((spacing * size[axis] as f64) as f32).to_le_bytes(),
        );
        put(52 + 4 * axis, 90f32.to_le_bytes());
        put(64 + 4 * axis, (axis as i32 + 1).to_le_bytes());
        let origin = geometry.origin().get(axis).copied().unwrap_or(0.0);
        put(196 + 4 * axis, (origin as f32).to_le_bytes());
    }
    put(12, mode.to_le_bytes());

    let values = image.cast::<f64>();
    let finite = values.data().iter().copied().filter(|v| v.is_finite());
    let (mut low, mut high, mut sum, mut count) = (f64::MAX, f64::MIN, 0.0, 0usize);
    for v in finite {
        low = low.min(v);
        high = high.max(v);
        sum += v;
        count += 1;
    }
    if count > 0 {
        put(76, (low as f32).to_le_bytes());
        put(80, (high as f32).to_le_bytes());
        put(84, ((sum / count as f64) as f32).to_le_bytes());
    }
    put(208, *b"MAP ");
    put(212, [0x44, 0x44, 0, 0]);

    let payload = raw::encode(image);
    raw::write_atomically(path, |w| {
        w.write_all(&header)?;
        Ok(w.write_all(&payload)?)
    })
}
