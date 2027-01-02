//! A structural check made before a file is handed to the DICOM parser.
//!
//! The parser allocates each value at the length the file declares, so a few
//! damaged bytes can ask for gigabytes. This walks the file first, without
//! reading values, and refuses:
//!
//! - a length that does not fit inside the file or its enclosing item,
//! - a numeric value whose length is not a whole number of numbers, which
//!   would leave the parser out of step with this check,
//! - delimiters and items anywhere but where the standard puts them,
//! - nesting deep enough to exhaust the stack.
//!
//! The walk must read element headers exactly as the parser does. Where the
//! two could differ, the file is refused.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use dicom_core::dictionary::{DataDictionary, DataDictionaryEntry, VirtualVr};
use dicom_core::{Tag, VR};
use dicom_dictionary_std::{StandardDataDictionary, uids};
use itk_core::{Error, Result};

const UNDEFINED: u32 = 0xFFFF_FFFF;
const ITEM: Tag = Tag(0xFFFE, 0xE000);
const ITEM_END: Tag = Tag(0xFFFE, 0xE00D);
const SEQUENCE_END: Tag = Tag(0xFFFE, 0xE0DD);
const PIXEL_DATA: Tag = Tag(0x7FE0, 0x0010);
const GROUP_LENGTH: Tag = Tag(0x0002, 0x0000);
const TRANSFER_SYNTAX: Tag = Tag(0x0002, 0x0010);
const SERIES_UID: Tag = Tag(0x0020, 0x000E);
/// Compressed as a whole, so its elements cannot be walked.
const DEFLATED: &str = "1.2.840.10008.1.2.1.99";

/// The deepest nesting accepted. Real objects stay within a handful.
const DEPTH_LIMIT: usize = 64;

/// How the elements of a data set are encoded.
#[derive(Clone, Copy)]
struct Encoding {
    explicit: bool,
    big_endian: bool,
}

/// The encoding of the file meta group, whatever the data set uses.
const META: Encoding = Encoding {
    explicit: true,
    big_endian: false,
};

/// A sequence or item that has been entered.
struct Level {
    sequence: bool,
    /// Where it ends, or `None` if a delimiter ends it.
    end: Option<u64>,
}

struct Walker {
    reader: BufReader<File>,
    position: u64,
    length: u64,
    encoding: Encoding,
    /// The series instance UID of the data set, once passed.
    series: Option<String>,
}

impl Walker {
    fn read<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut bytes = [0; N];
        self.reader
            .read_exact(&mut bytes)
            .map_err(|_| truncated())?;
        self.position += N as u64;
        Ok(bytes)
    }

    fn short(&mut self) -> Result<u16> {
        let b = self.read()?;
        Ok(if self.encoding.big_endian {
            u16::from_be_bytes(b)
        } else {
            u16::from_le_bytes(b)
        })
    }

    fn long(&mut self) -> Result<u32> {
        let b = self.read()?;
        Ok(if self.encoding.big_endian {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        })
    }

    fn tag(&mut self) -> Result<Tag> {
        Ok(Tag(self.short()?, self.short()?))
    }

    /// Refuses a declared length that runs past `limit`.
    fn fits(&self, length: u32, limit: u64) -> Result<u64> {
        let end = self.position + u64::from(length);
        if end > limit {
            return Err(Error::format(
                "a DICOM value is longer than the rest of the file or item",
            ));
        }
        Ok(end)
    }

    fn skip(&mut self, length: u32, limit: u64) -> Result<()> {
        let end = self.fits(length, limit)?;
        self.reader.seek_relative(i64::from(length))?;
        self.position = end;
        Ok(())
    }

    /// The VR and length that follow a tag.
    fn header(&mut self, tag: Tag) -> Result<(VR, u32)> {
        if !self.encoding.explicit {
            let vr = if tag == PIXEL_DATA || (tag.0 >> 8 == 0x60 && tag.1 == 0x3000) {
                VR::OW
            } else {
                StandardDataDictionary
                    .by_tag(tag)
                    .map_or(VR::UN, |entry| entry.vr().relaxed())
            };
            return Ok((vr, self.long()?));
        }
        // An unrecognised code counts as UN, which has a four byte length.
        let vr = VR::from_binary(self.read()?).unwrap_or(VR::UN);
        let length = match vr {
            VR::AE
            | VR::AS
            | VR::AT
            | VR::CS
            | VR::DA
            | VR::DS
            | VR::DT
            | VR::FL
            | VR::FD
            | VR::IS
            | VR::LO
            | VR::LT
            | VR::PN
            | VR::SH
            | VR::SL
            | VR::SS
            | VR::ST
            | VR::TM
            | VR::UI
            | VR::UL
            | VR::US => u32::from(self.short()?),
            _ => {
                self.read::<2>()?;
                self.long()?
            }
        };
        Ok((vr, length))
    }
}

fn truncated() -> Error {
    Error::format("the DICOM file is truncated")
}

fn misplaced() -> Error {
    Error::format("a DICOM item or delimiter is out of place")
}

/// Whether an element is US or SS depending on the pixels. After signed pixel
/// representation the parser reads it as SS, whatever the file calls it.
fn is_signed_or_not(tag: Tag) -> bool {
    StandardDataDictionary
        .by_tag(tag)
        .is_some_and(|entry| matches!(entry.vr(), VirtualVr::Xs))
}

/// The size of the numbers in a value, which its length must be a multiple of.
fn width(tag: Tag, vr: VR) -> u32 {
    match vr {
        VR::FD | VR::OD | VR::SV | VR::OV | VR::UV => 8,
        VR::AT | VR::UL | VR::SL | VR::FL | VR::OF | VR::OL => 4,
        VR::US | VR::SS | VR::OW => 2,
        _ if is_signed_or_not(tag) => 2,
        _ => 1,
    }
}

/// Reads the file meta group and returns the transfer syntax it names.
fn meta(walker: &mut Walker) -> Result<String> {
    let tag = walker.tag()?;
    let (_, length) = walker.header(tag)?;
    if tag != GROUP_LENGTH || length != 4 {
        return Err(Error::format("DICOM file meta group has no length"));
    }
    let group = walker.long()?;
    let end = walker.fits(group, walker.length)?;
    let mut syntax = Vec::new();
    while walker.position < end {
        let tag = walker.tag()?;
        let (_, length) = walker.header(tag)?;
        if tag.0 != 0x0002 || length == UNDEFINED {
            return Err(Error::format("DICOM file meta group"));
        }
        if tag == TRANSFER_SYNTAX {
            if length > 128 {
                return Err(Error::format("DICOM transfer syntax is too long"));
            }
            walker.fits(length, end)?;
            syntax.clear();
            for _ in 0..length {
                syntax.push(walker.read::<1>()?[0]);
            }
        } else {
            walker.skip(length, end)?;
        }
    }
    if walker.position != end {
        return Err(Error::format("DICOM file meta group length is wrong"));
    }
    Ok(String::from_utf8_lossy(&syntax)
        .trim_end_matches(['\0', ' '])
        .to_string())
}

/// Checks a DICOM Part 10 file, and that its pixels are not compressed. For a
/// compressed one, `series` is set to its series instance UID if that can be
/// told, so that a file of another series need not stop a directory being read.
pub fn check(path: &Path, series: &mut Option<String>) -> Result<()> {
    let file = File::open(path)?;
    let length = file.metadata()?.len();
    let mut walker = Walker {
        reader: BufReader::new(file),
        position: 0,
        length,
        encoding: META,
        series: None,
    };
    // The magic code follows a 128 byte preamble, which some files omit.
    if &walker.read::<4>()? != b"DICM" {
        walker.read::<124>()?;
        if &walker.read::<4>()? != b"DICM" {
            return Err(Error::format("not a DICOM file: no DICM preamble"));
        }
    } else if length >= 132 {
        let mut rest = [0; 128];
        walker
            .reader
            .read_exact(&mut rest)
            .map_err(|_| truncated())?;
        if &rest[124..] == b"DICM" {
            walker.position = 132;
        } else {
            walker.reader.seek_relative(-128)?;
        }
    }

    let syntax = meta(&mut walker)?;
    walker.encoding = match syntax.as_str() {
        uids::IMPLICIT_VR_LITTLE_ENDIAN => Encoding {
            explicit: false,
            big_endian: false,
        },
        uids::EXPLICIT_VR_LITTLE_ENDIAN => META,
        "1.2.840.10008.1.2.2" => Encoding {
            explicit: true,
            big_endian: true,
        },
        _ => {
            if syntax != DEFLATED {
                // The parser never sees this file: walk it, as far as its
                // pixels, only to learn which series it belongs to.
                walker.encoding = META;
                let _ = data_set(&mut walker);
                *series = walker.series;
            }
            return Err(Error::unsupported(format!(
                "compressed DICOM (transfer syntax {syntax}); decompress it first"
            )));
        }
    };
    data_set(&mut walker)
}

fn data_set(walker: &mut Walker) -> Result<()> {
    let mut levels: Vec<Level> = Vec::new();
    loop {
        while levels
            .last()
            .is_some_and(|l| l.end == Some(walker.position))
        {
            levels.pop();
        }
        // Too few bytes for another element: the parser ignores them too.
        if levels.is_empty() && walker.length - walker.position < 8 {
            return Ok(());
        }
        let limit = levels
            .iter()
            .rev()
            .find_map(|l| l.end)
            .unwrap_or(walker.length);
        if walker.position >= limit {
            return Err(truncated());
        }
        let tag = walker.tag()?;
        let inside = levels.last();
        if inside.is_some_and(|l| l.sequence) {
            // A sequence holds items, then its delimiter if it has no length.
            let length = walker.long()?;
            match tag {
                ITEM => {
                    let end = if length == UNDEFINED {
                        None
                    } else {
                        Some(walker.fits(length, limit)?)
                    };
                    levels.push(Level {
                        sequence: false,
                        end,
                    });
                }
                SEQUENCE_END if length == 0 && inside.is_some_and(|l| l.end.is_none()) => {
                    levels.pop();
                }
                _ => return Err(misplaced()),
            }
        } else if tag.0 == 0xFFFE {
            let length = walker.long()?;
            if tag != ITEM_END || length != 0 || inside.is_none_or(|l| l.end.is_some()) {
                return Err(misplaced());
            }
            levels.pop();
        } else {
            let (vr, length) = walker.header(tag)?;
            if length == UNDEFINED && tag == PIXEL_DATA {
                return Err(Error::unsupported(
                    "compressed pixel data in an uncompressed DICOM file",
                ));
            }
            // Read as numbers by the parser, so never a sequence.
            if is_signed_or_not(tag) && (vr == VR::SQ || length == UNDEFINED) {
                return Err(Error::format("a DICOM number is declared as a sequence"));
            }
            if length == UNDEFINED {
                levels.push(Level {
                    sequence: true,
                    end: None,
                });
            } else if vr == VR::SQ {
                let end = Some(walker.fits(length, limit)?);
                levels.push(Level {
                    sequence: true,
                    end,
                });
            } else if length % width(tag, vr) != 0 {
                return Err(Error::format("a DICOM number has an impossible length"));
            } else if tag == SERIES_UID && levels.is_empty() && length <= 128 {
                walker.fits(length, limit)?;
                let mut uid = Vec::new();
                for _ in 0..length {
                    uid.push(walker.read::<1>()?[0]);
                }
                let uid = String::from_utf8_lossy(&uid);
                walker.series = Some(uid.trim_end_matches(['\0', ' ']).to_string());
            } else {
                walker.skip(length, limit)?;
            }
        }
        if levels.len() > DEPTH_LIMIT {
            return Err(Error::unsupported("DICOM sequences nest too deeply"));
        }
    }
}
