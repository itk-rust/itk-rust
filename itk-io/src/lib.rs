//! Reading and writing medical images.
//!
//! | Format | Extensions | Read | Write |
//! | ------ | ---------- | ---- | ----- |
//! | NIfTI-1 | `.nii`, `.nii.gz`, `.hdr` with `.img` | yes | yes |
//! | NRRD | `.nrrd`, `.nhdr` | yes | yes |
//! | MetaImage | `.mha`, `.mhd` | yes | yes |
//! | PNG (2D grayscale) | `.png` | yes | 8 and 16 bit |
//! | DICOM (feature `dicom`) | `.dcm`, or a series directory | yes | see `itk-dicom` |
//! | Legacy VTK structured points | `.vtk` | yes | yes |
//! | MRC | `.mrc`, `.rec` | yes | yes |
//! | GIPL | `.gipl`, `.gipl.gz` | yes | yes |
//! | BMP (gray) | `.bmp` | yes | 2D `u8` |
//! | Bio-Rad | `.pic` | yes | `u8`, `u16` |
//! | Stimulate | `.spr` with `.sdt` | yes | yes |
//! | ITK transforms, text and MATLAB | `.tfm`, `.txt`, `.mat` | yes | yes |
//!
//! Geometry is always returned in millimetres in the LPS patient coordinate
//! system, as ITK does, whatever the file uses.
//!
//! Some NIfTI headers are read differently from ITK. Where both `sform` and
//! `qform` are set and disagree, `sform` is used, and ITK usually takes
//! `qform`. Where neither is set, the index axes are taken as RAS, and ITK
//! takes them as LPS. Where `sform` and `pixdim` disagree on spacing, `sform`
//! is used. `scl_inter` is ignored when `scl_slope` is zero.
//!
//! Directions are always unit vectors: other column lengths in a MetaImage
//! `TransformMatrix` are moved into the spacing. ITK leaves them in the matrix.
//!
//! ```no_run
//! let image = itk_io::read("head.nii.gz")?;
//! itk_io::write("head.nrrd", &image)?;
//! # Ok::<(), itk_core::Error>(())
//! ```

pub mod formats;
mod metaimage;
mod nifti;
mod nrrd;
mod png_format;
mod raw;
pub mod registration_transform_file;
pub mod transform_file;

use std::path::Path;

use itk_core::{AnyImage, Error, Result};

#[cfg(feature = "dicom")]
pub use itk_dicom as dicom;

/// A file format, chosen by file name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// NIfTI-1 single file.
    Nifti,
    /// NIfTI-1 header and image pair (`.hdr` and `.img`). Unlike ITK, Analyze
    /// 7.5 headers are refused.
    NiftiPair,
    /// Legacy VTK structured points, as ITK's `VTKImageIO`. Unlike ITK: binary
    /// files are written; an oblique image is refused, not flattened; a single
    /// slice that is placed or spaced in z stays 3D; cell data, short data, and
    /// binary data without `LOOKUP_TABLE` are refused.
    Vtk,
    /// MRC, as ITK's `MRCImageIO`; a 2D image reads back as one slice. Unlike
    /// ITK: mode 0 is signed if the file says so (an IMOD flag or MRC2014
    /// version); a non-zero `nxstart`, another axis order, skewed cells, and
    /// short data are refused; an oblique image is not written.
    Mrc,
    /// GIPL, as ITK's `GiplImageIO`; a 2D image reads back as one slice. As in
    /// ITK, its matrix and calibration fields are ignored. Unlike ITK, short
    /// data is refused and an oblique image is not written.
    Gipl,
    /// Windows bitmap, as ITK's `BMPImageIO`, but only of gray levels: 8 bits
    /// with a gray palette, read as `u8` where ITK expands to RGB. Colour and
    /// 24 or 32 bit files are refused. No geometry. Unlike ITK, the later and
    /// the OS/2 headers are read correctly, and short data is refused.
    Bmp,
    /// Bio-Rad confocal image, as ITK's `BioRadImageIO`. One spacing for all
    /// axes. Unlike ITK: files with axis calibration notes are refused; 16-bit
    /// pixels are written little-endian (ITK writes them swapped); anisotropic
    /// spacing and an origin are refused, not dropped.
    BioRad,
    /// Stimulate header and data, as ITK's `StimulateImageIO`. Unlike ITK:
    /// `LWORD` is 32 bit; `u8`, `u16`, and `f64`, which ITK writes but cannot
    /// read, and `i32`, which it misreads, are not written; an oblique image is
    /// not written.
    Stimulate,
    /// NRRD.
    Nrrd,
    /// MetaImage.
    MetaImage,
    /// PNG.
    Png,
    /// A DICOM file or a directory holding one series.
    Dicom,
}

impl Format {
    /// The format a path names, by extension; a directory is DICOM.
    ///
    /// # Errors
    ///
    /// If the extension is not one this crate handles.
    pub fn of(path: &Path) -> Result<Self> {
        if path.is_dir() {
            return Ok(Self::Dicom);
        }
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let ends = |suffixes: &[&str]| suffixes.iter().any(|s| name.ends_with(s));
        if ends(&[".nii", ".nii.gz"]) {
            Ok(Self::Nifti)
        } else if ends(&[".hdr", ".img", ".hdr.gz", ".img.gz"]) {
            Ok(Self::NiftiPair)
        } else if ends(&[".vtk"]) {
            Ok(Self::Vtk)
        } else if ends(&[".mrc", ".rec"]) {
            Ok(Self::Mrc)
        } else if ends(&[".gipl", ".gipl.gz"]) {
            Ok(Self::Gipl)
        } else if ends(&[".bmp"]) {
            Ok(Self::Bmp)
        } else if ends(&[".pic"]) {
            Ok(Self::BioRad)
        } else if ends(&[".spr"]) {
            Ok(Self::Stimulate)
        } else if ends(&[".nrrd", ".nhdr"]) {
            Ok(Self::Nrrd)
        } else if ends(&[".mha", ".mhd"]) {
            Ok(Self::MetaImage)
        } else if ends(&[".png"]) {
            Ok(Self::Png)
        } else if ends(&[".dcm", ".dicom"]) {
            Ok(Self::Dicom)
        } else {
            Err(Error::unsupported(format!(
                "cannot tell the format of {}; use .nii, .nii.gz, .hdr, .img, .nrrd, .mha, .mhd, .vtk, .mrc, .rec, .gipl, .png, .bmp, .pic, .spr, .dcm, or a DICOM directory",
                path.display()
            )))
        }
    }
}

/// Options for [`write_with`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WriteOptions {
    /// Compress the pixels in NRRD and MetaImage files. NIfTI is compressed
    /// exactly when the name ends in `.nii.gz`.
    pub compress: bool,
}

/// Reads an image, choosing the format by file name.
///
/// # Errors
///
/// If the file cannot be read, is malformed, or uses an unsupported feature.
pub fn read(path: impl AsRef<Path>) -> Result<AnyImage> {
    let path = path.as_ref();
    // A path that is not there is reported as that, not as an unknown format.
    std::fs::metadata(path).map_err(|e| naming(path, e.into()))?;
    // This names the path itself.
    let format = Format::of(path)?;
    read_format(path, format).map_err(|e| naming(path, e))
}

/// Reads the DICOM series with the given UID from a directory.
///
/// # Errors
///
/// As [`read()`], and if the path is not a directory or holds no such series.
#[cfg(feature = "dicom")]
pub fn read_series(path: impl AsRef<Path>, series_uid: &str) -> Result<AnyImage> {
    let path = path.as_ref();
    let chosen = || {
        if !std::fs::metadata(path)?.is_dir() {
            return Err(Error::invalid(
                "a series is chosen from a DICOM directory, not a file",
            ));
        }
        itk_dicom::read_series(path, Some(series_uid))
    };
    chosen().map_err(|e| naming(path, e))
}

/// Says which file an error was about, if it does not already.
fn naming(path: &Path, error: Error) -> Error {
    let name = path.display().to_string();
    let directory = name.trim_end_matches(std::path::is_separator);
    let named = |message: String| {
        // Either the path itself, or a file inside the directory it names.
        let already = message
            .strip_prefix(directory)
            .is_some_and(|rest| rest.starts_with(|c| c == ':' || std::path::is_separator(c)));
        if already {
            message
        } else {
            format!("{name}: {message}")
        }
    };
    match error {
        Error::Invalid(m) => Error::invalid(named(m)),
        Error::Unsupported(m) => Error::unsupported(named(m)),
        Error::Format(m) => Error::format(named(m)),
        Error::Io(e) => Error::Io(std::io::Error::new(e.kind(), named(e.to_string()))),
        other => other,
    }
}

fn read_format(path: &Path, format: Format) -> Result<AnyImage> {
    match format {
        Format::Nifti => nifti::read(path),
        Format::NiftiPair => formats::nifti_pair::read(path),
        Format::Vtk => formats::vtk::read(path),
        Format::Mrc => formats::mrc::read(path),
        Format::Gipl => formats::gipl::read(path),
        Format::Bmp => formats::bmp::read(path),
        Format::BioRad => formats::biorad::read(path),
        Format::Stimulate => formats::stimulate::read(path),
        Format::Nrrd => nrrd::read(path),
        Format::MetaImage => metaimage::read(path),
        Format::Png => png_format::read(path),
        #[cfg(feature = "dicom")]
        Format::Dicom => {
            if path.is_dir() {
                itk_dicom::read_series(path, None)
            } else {
                itk_dicom::read_file(path)
            }
        }
        #[cfg(not(feature = "dicom"))]
        Format::Dicom => Err(Error::unsupported("built without the `dicom` feature")),
    }
}

/// Writes an image, choosing the format by file name.
///
/// # Errors
///
/// If the format cannot hold the image or the file cannot be written.
pub fn write(path: impl AsRef<Path>, image: &AnyImage) -> Result<()> {
    write_with(path, image, WriteOptions::default())
}

/// [`write()`] with options.
///
/// # Errors
///
/// As [`write()`].
pub fn write_with(path: impl AsRef<Path>, image: &AnyImage, options: WriteOptions) -> Result<()> {
    let path = path.as_ref();
    let format = Format::of(path)?;
    write_format(path, format, image, options).map_err(|e| naming(path, e))
}

fn write_format(
    path: &Path,
    format: Format,
    image: &AnyImage,
    options: WriteOptions,
) -> Result<()> {
    match format {
        Format::Nifti => nifti::write(path, image),
        Format::NiftiPair => formats::nifti_pair::write(path, image),
        Format::Vtk => formats::vtk::write(path, image),
        Format::Mrc => formats::mrc::write(path, image),
        Format::Gipl => formats::gipl::write(path, image),
        Format::Bmp => formats::bmp::write(path, image),
        Format::BioRad => formats::biorad::write(path, image),
        Format::Stimulate => formats::stimulate::write(path, image),
        Format::Nrrd => nrrd::write(path, image, options),
        Format::MetaImage => metaimage::write(path, image, options),
        Format::Png => png_format::write(path, image),
        Format::Dicom => Err(Error::unsupported(
            "general DICOM writing is not supported; write .nii.gz, .nrrd, or .mha",
        )),
    }
}
