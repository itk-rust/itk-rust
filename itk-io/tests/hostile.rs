//! Damaged and hostile files must produce an error or an image, never a panic.
//!
//! Deterministic: each failure names the format and the round that caused it.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};

use itk_core::{AnyImage, Geometry, Image};
use itk_io::{WriteOptions, transform_file};

/// Rounds of damage per starting file. Raise it for a longer search.
const ROUNDS: u64 = 1500;

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// Values that tend to break arithmetic, as text and as little-endian bytes.
const WORDS: [&str; 16] = [
    "0",
    "-1",
    "1",
    "4",
    "5",
    "65535",
    "4294967295",
    "18446744073709551615",
    "9223372036854775807",
    "1e308",
    "-1e308",
    "nan",
    "inf",
    "(",
    ",",
    "..",
];

fn damage(original: &[u8], random: &mut Random) -> Vec<u8> {
    let mut bytes = original.to_vec();
    for _ in 0..=random.below(3) {
        if bytes.is_empty() {
            break;
        }
        // Headers come first, so look there more often.
        let reach = if random.below(4) == 0 {
            bytes.len()
        } else {
            bytes.len().min(400)
        };
        let at = random.below(reach);
        match random.below(7) {
            0 => bytes[at] ^= 1 << random.below(8),
            1 => bytes[at] = random.next() as u8,
            2 => bytes.truncate(at),
            3 => {
                let value: u32 =
                    [0, 1, 0x7fff, 0xffff, 0x7fff_ffff, 0xffff_ffff, 0x7fc0_0000][random.below(7)];
                for (k, b) in value.to_le_bytes().into_iter().enumerate() {
                    if let Some(slot) = bytes.get_mut(at + k) {
                        *slot = b;
                    }
                }
            }
            4 => {
                let word = WORDS[random.below(WORDS.len())].bytes();
                bytes.splice(at..at, word);
            }
            5 => {
                // Replace one number with an extreme one.
                let start = (at..reach).find(|&i| bytes[i].is_ascii_digit());
                if let Some(start) = start {
                    let end = (start..bytes.len())
                        .find(|&i| !bytes[i].is_ascii_digit())
                        .unwrap_or(bytes.len());
                    let word = WORDS[random.below(WORDS.len())].bytes();
                    bytes.splice(start..end, word);
                }
            }
            _ => {
                let end = at + random.below(bytes.len() - at);
                bytes.drain(at..end);
            }
        }
    }
    bytes
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("itk-hostile-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sample() -> AnyImage {
    let geometry = Geometry::new(&[5, 4, 3])
        .and_then(|g| g.with_spacing(&[0.5, 1.0, 2.0]))
        .and_then(|g| g.with_origin(&[1.0, -2.0, 3.0]))
        .unwrap();
    Image::from_fn(geometry, |i| (i[0] * 100 + i[1] * 10 + i[2]) as i16)
        .unwrap()
        .into()
}

fn flat() -> AnyImage {
    let geometry = Geometry::new(&[6, 5]).unwrap();
    Image::from_fn(geometry, |i| (i[0] + i[1]) as u8)
        .unwrap()
        .into()
}

fn survives(original: &Path, read: impl Fn(&Path) -> bool) {
    let bytes = std::fs::read(original).unwrap();
    let name = original.file_name().unwrap().to_str().unwrap();
    let target = original.with_file_name(format!("damaged-{name}"));
    assert!(read(original), "{name}: the undamaged file must read");
    let mut random = Random(bytes.len() as u64);
    for round in 0..ROUNDS {
        std::fs::write(&target, damage(&bytes, &mut random)).unwrap();
        let outcome = catch_unwind(AssertUnwindSafe(|| read(&target)));
        assert!(outcome.is_ok(), "{name}: panic in round {round}");
    }
}

#[test]
fn damaged_images_do_not_panic() {
    let dir = Scratch::new("images");
    let plain = WriteOptions { compress: false };
    let packed = WriteOptions { compress: true };
    for (name, image, options) in [
        ("a.nii", sample(), plain),
        ("b.nii.gz", sample(), plain),
        ("c.nrrd", sample(), plain),
        ("d.nrrd", sample(), packed),
        ("e.mha", sample(), plain),
        ("f.mha", sample(), packed),
        ("g.png", flat(), plain),
    ] {
        let path = dir.0.join(name);
        itk_io::write_with(&path, &image, options).unwrap();
        survives(&path, |p| itk_io::read(p).is_ok());
    }
}

#[test]
fn damaged_transforms_do_not_panic() {
    let dir = Scratch::new("transforms");
    let path = dir.0.join("t.tfm");
    let affine = itk_core::transform::Affine::identity(3);
    transform_file::write(&path, &affine).unwrap();
    survives(&path, |p| transform_file::read(p).is_ok());
}

#[cfg(unix)]
#[test]
fn writing_does_not_follow_a_link_planted_at_the_temporary_name() {
    let dir = Scratch::new("planted");
    let victim = dir.0.join("victim");
    std::fs::write(&victim, "keep me").unwrap();
    let pid = std::process::id();
    for serial in 0..200 {
        let link = dir.0.join(format!("out.nrrd.{pid}.{serial}.partial"));
        std::os::unix::fs::symlink(&victim, link).unwrap();
    }
    let path = dir.0.join("out.nrrd");
    itk_io::write(&path, &sample()).unwrap();
    assert_eq!(std::fs::read_to_string(&victim).unwrap(), "keep me");
    assert!(itk_io::read(&path).is_ok());
    assert!(!path.is_symlink());
}
