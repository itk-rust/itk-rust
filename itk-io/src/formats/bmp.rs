//! Windows bitmaps (`.bmp`) of gray levels, as ITK's `BMPImageIO`. Like PNG,
//! the image carries no geometry.

use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

use itk_core::{AnyImage, Error, Geometry, Image, Result};

use super::{fixed, skip};
use crate::raw;

const FORMAT: &str = "BMP";
/// The largest bitmap accepted, in pixels.
const PIXEL_LIMIT: u64 = 1 << 28;
/// The largest run-length encoded bitmap, which may name far more pixels than
/// it stores.
const RLE_PIXEL_LIMIT: u64 = 1 << 26;
/// The largest gap between the palette and the pixels.
const GAP_LIMIT: u64 = 1 << 20;

pub(crate) fn read(path: &Path) -> Result<AnyImage> {
    let mut reader = BufReader::new(File::open(path)?);
    let file_header: [u8; 14] = fixed(&mut reader, FORMAT)?;
    if !file_header.starts_with(b"BM") {
        return Err(Error::format("not a BMP file"));
    }
    let word = |b: &[u8], at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
    let long = |b: &[u8], at: usize| u32::from(word(b, at)) | u32::from(word(b, at + 2)) << 16;
    let data_offset = u64::from(long(&file_header, 10));
    let info_size = u32::from_le_bytes(fixed(&mut reader, FORMAT)?);
    if !matches!(info_size, 12 | 40 | 52 | 56 | 108 | 124) {
        return Err(Error::unsupported(format!(
            "BMP header of {info_size} bytes"
        )));
    }
    let mut info = vec![0; info_size as usize - 4];
    reader.read_exact(&mut info)?;

    // The original OS/2 header has short sizes and three-byte palette entries.
    let core = info_size == 12;
    let (width, height, depth, compression, used) = if core {
        (
            i64::from(word(&info, 0)),
            i64::from(word(&info, 2)),
            word(&info, 6),
            0,
            0,
        )
    } else {
        (
            i64::from(long(&info, 0) as i32),
            i64::from(long(&info, 4) as i32),
            word(&info, 10),
            long(&info, 12),
            long(&info, 28),
        )
    };
    match depth {
        8 => {}
        24 | 32 => return Err(Error::unsupported("multi-component pixels (color BMP)")),
        other => return Err(Error::unsupported(format!("{other}-bit BMP"))),
    }
    let rle = match compression {
        0 => false,
        1 => true,
        other => return Err(Error::unsupported(format!("BMP compression {other}"))),
    };
    if width <= 0 || height == 0 || (rle && height < 0) {
        return Err(Error::format("BMP size"));
    }
    let limit = if rle { RLE_PIXEL_LIMIT } else { PIXEL_LIMIT };
    let (width, rows) = (width.unsigned_abs(), height.unsigned_abs());
    if width.checked_mul(rows).is_none_or(|n| n > limit) {
        return Err(Error::unsupported("BMP is too large"));
    }
    let (width, rows) = (width as usize, rows as usize);

    let colors = if used == 0 { 256 } else { used };
    if colors > 256 {
        return Err(Error::format("BMP palette has more than 256 colors"));
    }
    let entry = if core { 3 } else { 4 };
    let mut palette = vec![0; colors as usize * entry];
    reader.read_exact(&mut palette)?;
    let gap = data_offset
        .checked_sub(14 + u64::from(info_size) + palette.len() as u64)
        .filter(|&g| g <= GAP_LIMIT)
        .ok_or_else(|| Error::format("BMP pixel offset"))?;
    skip(&mut reader, gap, FORMAT)?;

    // The gray level of each palette index.
    let level = |index: u8| -> Result<u8> {
        let at = usize::from(index) * entry;
        let color = palette
            .get(at..at + 3)
            .ok_or_else(|| Error::format("BMP pixel outside the palette"))?;
        if color[0] != color[1] || color[1] != color[2] {
            return Err(Error::unsupported("multi-component pixels (color palette)"));
        }
        Ok(color[0])
    };
    let mut pixels = if rle {
        run_length(reader, width, rows, level)?
    } else {
        let stride = (width + 3) & !3;
        let total = stride * rows;
        let mut bytes = Vec::with_capacity(total.min(1 << 26));
        reader.take(total as u64).read_to_end(&mut bytes)?;
        if bytes.len() < total {
            return Err(Error::format("pixel data is truncated"));
        }
        bytes
            .chunks_exact(stride)
            .flat_map(|row| &row[..width])
            .map(|&index| level(index))
            .collect::<Result<Vec<u8>>>()?
    };
    // Rows are stored bottom up unless the height is negative.
    if height > 0 {
        for y in 0..rows / 2 {
            let (top, bottom) = pixels.split_at_mut((rows - 1 - y) * width);
            top[y * width..(y + 1) * width].swap_with_slice(&mut bottom[..width]);
        }
    }
    Ok(Image::new(Geometry::new(&[width, rows])?, pixels)?.into())
}

/// Decodes 8-bit run-length encoding into gray levels, bottom row first. Pixels
/// the encoding skips are 0; ITK leaves them unset, so its value can be anything.
fn run_length(
    reader: impl BufRead,
    width: usize,
    rows: usize,
    level: impl Fn(u8) -> Result<u8>,
) -> Result<Vec<u8>> {
    // No encoding needs more than two bytes a pixel and two a row.
    let limit = (width * rows * 3 + rows * 4 + 16) as u64;
    let mut bytes = reader.take(limit).bytes();
    let mut next = || -> Result<u8> {
        bytes
            .next()
            .ok_or_else(|| Error::format("BMP run-length data is truncated"))?
            .map_err(Error::from)
    };
    let mut pixels = vec![0u8; width * rows];
    let (mut x, mut y) = (0usize, 0usize);
    let overrun = || Error::format("BMP run-length data leaves the image");
    loop {
        let (count, value) = (usize::from(next()?), next()?);
        if count > 0 {
            if y >= rows || x + count > width {
                return Err(overrun());
            }
            pixels[y * width + x..][..count].fill(level(value)?);
            x += count;
            continue;
        }
        match value {
            0 => {
                x = 0;
                y += 1;
            }
            1 => return Ok(pixels),
            2 => {
                x += usize::from(next()?);
                y += usize::from(next()?);
            }
            n => {
                let n = usize::from(n);
                if y >= rows || x + n > width {
                    return Err(overrun());
                }
                for i in 0..n {
                    pixels[y * width + x + i] = level(next()?)?;
                }
                x += n;
                if n % 2 == 1 {
                    next()?;
                }
            }
        }
        if x > width || y > rows {
            return Err(overrun());
        }
    }
}

pub(crate) fn write(path: &Path, image: &AnyImage) -> Result<()> {
    let AnyImage::U8(image) = image else {
        return Err(Error::unsupported(format!(
            "BMP holds u8, not {}; window the image to u8 first",
            image.pixel_type()
        )));
    };
    let &[width, rows] = image.geometry().size() else {
        return Err(Error::unsupported(
            "BMP holds 2D images; extract a slice first",
        ));
    };
    let too_large = || Error::unsupported("BMP is too large");
    let stride = width.checked_add(3).ok_or_else(too_large)? & !3;
    const OFFSET: u32 = 14 + 40 + 1024;
    let data_size = stride
        .checked_mul(rows)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n <= u32::MAX - OFFSET)
        .ok_or_else(too_large)?;
    let side = |v: usize| i32::try_from(v).map_err(|_| too_large());
    // Pixels per metre, as ITK records the spacing; it does not read it back.
    let per_metre = |axis: usize| (1000.0 / image.geometry().spacing()[axis]).round() as i32;

    let mut header = Vec::with_capacity(OFFSET as usize);
    header.extend_from_slice(b"BM");
    header.extend_from_slice(&(OFFSET + data_size).to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    header.extend_from_slice(&OFFSET.to_le_bytes());
    header.extend_from_slice(&40u32.to_le_bytes());
    header.extend_from_slice(&side(width)?.to_le_bytes());
    header.extend_from_slice(&side(rows)?.to_le_bytes());
    header.extend_from_slice(&1u16.to_le_bytes());
    header.extend_from_slice(&8u16.to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    header.extend_from_slice(&data_size.to_le_bytes());
    header.extend_from_slice(&per_metre(0).to_le_bytes());
    header.extend_from_slice(&per_metre(1).to_le_bytes());
    header.extend_from_slice(&256u32.to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    for v in 0..=u8::MAX {
        header.extend_from_slice(&[v, v, v, 0]);
    }

    raw::write_atomically(path, |w| {
        w.write_all(&header)?;
        for row in image.data().chunks_exact(width).rev() {
            w.write_all(row)?;
            w.write_all(&[0; 3][..stride - width])?;
        }
        Ok(())
    })
}
