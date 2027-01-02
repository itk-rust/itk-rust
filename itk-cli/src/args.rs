use std::path::PathBuf;

use clap::{Args, Parser, Subcommand, ValueEnum};

const CREDIT: &str =
    "An independent Rust project inspired by the Insight Toolkit (ITK), https://itk.org.
ITK is copyright NumFOCUS and the Insight Software Consortium, Apache License 2.0.
This project is not affiliated with or endorsed by them. Not a medical device.";

/// Read, convert, filter, segment, register, and fake medical images.
///
/// Inputs may be .nii, .nii.gz, .hdr/.img, .nrrd, .nhdr, .mha, .mhd, .vtk, .mrc,
/// .gipl, .bmp, .pic, .spr, .png, .dcm, or a directory holding one DICOM series.
#[derive(Parser)]
#[command(name = "itk", bin_name = "itk", version, after_help = CREDIT)]
pub struct Cli {
    /// Absent when the command is run bare, which prints the help.
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Args)]
pub struct Files {
    /// The image to read.
    pub input: PathBuf,
    /// The image to write.
    pub output: PathBuf,
    /// Compress NRRD or MetaImage output.
    #[arg(long)]
    pub compress: bool,
}

#[derive(Subcommand)]
pub enum Command {
    /// Print size, spacing, origin, direction, and pixel type.
    Info {
        /// The image to read.
        input: PathBuf,
        /// Also print intensity statistics.
        #[arg(long)]
        stats: bool,
        /// The series to read, from a DICOM directory holding several.
        #[arg(long, value_name = "UID")]
        series: Option<String>,
    },
    /// Change file format or pixel type.
    Convert {
        #[command(flatten)]
        files: Files,
        /// Pixel type: u8, i8, u16, i16, u32, i32, f32, f64. Values saturate.
        #[arg(long = "type", value_name = "TYPE")]
        pixel_type: Option<String>,
        /// The series to read, from a DICOM directory holding several.
        #[arg(long, value_name = "UID")]
        series: Option<String>,
    },
    /// Apply an image filter.
    #[command(subcommand)]
    Filter(Filter),
    /// Make or clean up masks and label maps.
    #[command(subcommand)]
    Segment(Segment),
    /// Align a moving image to a fixed image.
    Register {
        /// The image that stays still.
        fixed: PathBuf,
        /// The image to align.
        moving: PathBuf,
        /// Write the aligned moving image, on the fixed grid.
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Write the transform as an ITK .tfm file.
        #[arg(long)]
        transform_out: Option<PathBuf>,
        /// The family of transform.
        #[arg(long, value_enum, default_value_t = KindArg::Rigid)]
        kind: KindArg,
        /// The similarity metric.
        #[arg(long, value_enum, default_value_t = MetricArg::MeanSquares)]
        metric: MetricArg,
        /// Start by aligning the image centres.
        #[arg(long)]
        center_init: bool,
        /// The most iterations per resolution level.
        #[arg(long, default_value_t = 200)]
        iterations: usize,
    },
    /// Resample an image onto a reference grid through a transform file.
    Apply {
        /// The image whose grid the output takes.
        #[arg(long)]
        reference: PathBuf,
        /// An ITK .tfm file mapping reference points to input points.
        #[arg(long)]
        transform: Option<PathBuf>,
        #[command(flatten)]
        files: Files,
        /// Use nearest-neighbour interpolation (for label maps).
        #[arg(long)]
        nearest: bool,
        /// The value outside the input.
        #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
        default_value: f64,
    },
    /// Print Dice and Jaccard overlap for each label of two label maps.
    Compare {
        /// The first label map.
        first: PathBuf,
        /// The second label map.
        second: PathBuf,
    },
    /// Write synthetic test images. No patient data.
    Fake {
        /// Which phantom.
        #[arg(value_enum)]
        phantom: PhantomArg,
        /// The image to write, or a directory with --dicom.
        output: PathBuf,
        /// Pixels per axis, such as 128,128,64.
        #[arg(long, value_delimiter = ',')]
        size: Vec<usize>,
        /// CT noise, as a standard deviation in Hounsfield units.
        #[arg(long, default_value_t = 3.0)]
        noise: f64,
        /// The random seed.
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Also write the ground-truth labels (CT phantoms).
        #[arg(long)]
        labels: Option<PathBuf>,
        /// Write a DICOM series into the output directory.
        #[arg(long)]
        dicom: bool,
    },
}

#[derive(Subcommand)]
pub enum Filter {
    /// Gaussian smoothing.
    Gaussian {
        #[command(flatten)]
        files: Files,
        /// Standard deviation in millimetres.
        #[arg(long)]
        sigma: f64,
    },
    /// Median of a box neighbourhood.
    Median {
        #[command(flatten)]
        files: Files,
        /// Radius in pixels.
        #[arg(long, default_value_t = 1)]
        radius: usize,
    },
    /// Mean of a box neighbourhood.
    Mean {
        #[command(flatten)]
        files: Files,
        /// Radius in pixels.
        #[arg(long, default_value_t = 1)]
        radius: usize,
    },
    /// Gradient magnitude.
    Gradient {
        #[command(flatten)]
        files: Files,
        /// Gaussian smoothing first, in millimetres.
        #[arg(long, default_value_t = 0.0)]
        sigma: f64,
    },
    /// Laplacian.
    Laplacian {
        #[command(flatten)]
        files: Files,
    },
    /// 1 where lower <= value <= upper, else 0.
    Threshold {
        #[command(flatten)]
        files: Files,
        /// The lowest value inside.
        #[arg(long, allow_hyphen_values = true)]
        lower: Option<f64>,
        /// The highest value inside.
        #[arg(long, allow_hyphen_values = true)]
        upper: Option<f64>,
    },
    /// Radiology window to u8, for viewing.
    Window {
        #[command(flatten)]
        files: Files,
        /// Window centre.
        #[arg(long, allow_hyphen_values = true)]
        center: f64,
        /// Window width.
        #[arg(long)]
        width: f64,
    },
    /// Map the value range linearly, keeping the pixel type.
    Rescale {
        #[command(flatten)]
        files: Files,
        /// The new minimum.
        #[arg(long, allow_hyphen_values = true)]
        min: f64,
        /// The new maximum.
        #[arg(long, allow_hyphen_values = true)]
        max: f64,
    },
    /// Change the spacing.
    Resample {
        #[command(flatten)]
        files: Files,
        /// Millimetres per axis, such as 1,1,1.
        #[arg(long, value_delimiter = ',', required = true)]
        spacing: Vec<f64>,
        /// Use nearest-neighbour interpolation (for label maps).
        #[arg(long)]
        nearest: bool,
    },
    /// Crop to a box.
    Crop {
        #[command(flatten)]
        files: Files,
        /// The first index, such as 10,10,0.
        #[arg(long, value_delimiter = ',', required = true)]
        start: Vec<usize>,
        /// The size of the box.
        #[arg(long, value_delimiter = ',', required = true)]
        size: Vec<usize>,
    },
    /// Downsample by averaging blocks.
    Shrink {
        #[command(flatten)]
        files: Files,
        /// Factor per axis, such as 2,2,1.
        #[arg(long, value_delimiter = ',', required = true)]
        factor: Vec<usize>,
    },
    /// Mirror one axis.
    Flip {
        #[command(flatten)]
        files: Files,
        /// 0 for x, 1 for y, 2 for z.
        #[arg(long)]
        axis: usize,
    },
    /// Extract one slice.
    Slice {
        #[command(flatten)]
        files: Files,
        /// 0 for x, 1 for y, 2 for z.
        #[arg(long, default_value_t = 2)]
        axis: usize,
        /// Which slice; the middle one if not given.
        #[arg(long)]
        index: Option<usize>,
    },
    /// Maximum intensity projection.
    Mip {
        #[command(flatten)]
        files: Files,
        /// 0 for x, 1 for y, 2 for z.
        #[arg(long, default_value_t = 2)]
        axis: usize,
    },
}

#[derive(Subcommand)]
pub enum Segment {
    /// Otsu's automatic threshold; marks the brighter class.
    Otsu {
        #[command(flatten)]
        files: Files,
        /// Histogram bins.
        #[arg(long, default_value_t = 256)]
        bins: usize,
    },
    /// Label separate objects of a mask, largest first.
    Connected {
        #[command(flatten)]
        files: Files,
        /// Count diagonal neighbours as connected.
        #[arg(long)]
        full: bool,
        /// Drop objects with fewer pixels.
        #[arg(long, default_value_t = 0)]
        min_size: usize,
    },
    /// Grow a region from seeds through a value range.
    Grow {
        #[command(flatten)]
        files: Files,
        /// A seed index such as 64,64,32. May repeat.
        #[arg(long, required = true)]
        seed: Vec<String>,
        /// The lowest value inside.
        #[arg(long, allow_hyphen_values = true)]
        lower: f64,
        /// The highest value inside.
        #[arg(long, allow_hyphen_values = true)]
        upper: f64,
    },
    /// Binary morphology on a mask.
    Morphology {
        /// The operation.
        #[arg(value_enum)]
        operation: Operation,
        #[command(flatten)]
        files: Files,
        /// Radius in pixels.
        #[arg(long, default_value_t = 1)]
        radius: usize,
    },
    /// Fill holes that do not reach the border.
    FillHoles {
        #[command(flatten)]
        files: Files,
    },
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Operation {
    Dilate,
    Erode,
    Open,
    Close,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum KindArg {
    Translation,
    Rigid,
    Affine,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum MetricArg {
    MeanSquares,
    Correlation,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum PhantomArg {
    HeadCt,
    ChestCt,
    SheppLogan,
    Sphere,
    Checkerboard,
}
