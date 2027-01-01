//! Reading DICOM images and series, and writing synthetic series.
//!
//! Reading handles single-frame and multi-frame monochrome images in the
//! uncompressed (native) transfer syntaxes. Modality rescale is applied, so CT
//! values come back in Hounsfield units, and an RT dose grid is scaled to its
//! dose units. `MONOCHROME1` values are returned as stored; ITK negates them. A series is ordered by patient
//! position, and is rejected if its slices are not evenly spaced, since a
//! silently wrong grid would give wrong measurements. Reports and other objects
//! without an image are skipped. Damaged files are refused before they are
//! parsed, so that they cannot demand more memory than they are long.
//!
//! Writing produces Secondary Capture objects for test data. It is not a
//! conformant writer for clinical archives.

mod guard;
mod read;
mod write;

pub use read::{read_file, read_series};
pub use write::{SeriesInfo, write_series};
