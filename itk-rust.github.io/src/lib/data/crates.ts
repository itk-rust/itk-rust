export const ORG = 'https://github.com/itk-rust';
export const REPO = 'https://github.com/itk-rust/itk-rust';

export interface Crate {
  slug: string;
  summary: string;
  /** Names from ITK this crate takes after. */
  itk: string;
  features: string[];
  example: string;
}

export const CRATES: Crate[] = [
  {
    slug: 'itk',
    summary: 'The crate to add: every library by feature, and the itk command.',
    itk: 'The toolkit as a whole.',
    features: [
      'io, dicom, filter, segmentation, registration, fake: one module each',
      'full: all of the libraries',
      'cli (default): full, plus the itk binary, so that cargo install itk works'
    ],
    example: `use itk::{filter, io};

let image = io::read("head.nii.gz")?.cast::<i16>();
let smooth = filter::gaussian(&image, 1.0)?;
io::write("smooth.nrrd", &smooth.into())?;`
  },
  {
    slug: 'itk-core',
    summary: 'Images with physical geometry, pixel types, interpolators, and transforms.',
    itk: 'itk::Image, InterpolateImageFunction, Euler and affine transforms.',
    features: [
      '1 to 4 axes; u8, i8, u16, i16, u32, i32, f32, f64',
      'Spacing, origin, and direction in LPS millimetres',
      'No third-party dependencies'
    ],
    example: `use itk_core::{Geometry, Image};

let geometry = Geometry::new(&[4, 3])?.with_spacing(&[0.5, 2.0])?;
let image = Image::from_fn(geometry, |i| (i[0] + 10 * i[1]) as u16)?;
assert_eq!(image.get(&[1, 2]), Some(21));`
  },
  {
    slug: 'itk-io',
    summary: 'Read and write NIfTI, NRRD, MetaImage, PNG, VTK, MRC, GIPL, and ITK transform files.',
    itk: 'ImageFileReader, ImageFileWriter, TransformFileReader.',
    features: [
      'NIfTI-1 (.nii, .nii.gz) with RAS to LPS conversion',
      'NRRD and MetaImage, compressed or not',
      '2D grayscale PNG, 8 and 16 bit',
      'Legacy VTK, MRC, GIPL, BMP, Bio-Rad, Stimulate, and image series'
    ],
    example: `let image = itk_io::read("head.nii.gz")?;
itk_io::write("head.mha", &image)?;`
  },
  {
    slug: 'itk-dicom',
    summary: 'Read DICOM files and series; write synthetic series for tests.',
    itk: 'GDCMImageIO and ImageSeriesReader.',
    features: [
      'Uncompressed transfer syntaxes, monochrome',
      'Rescale applied, so CT is in Hounsfield units',
      'Refuses missing or unevenly spaced slices instead of guessing'
    ],
    example: `let volume = itk_dicom::read_series("series/", None)?;`
  },
  {
    slug: 'itk-filter',
    summary: 'Pixel math, smoothing, derivatives, diffusion, grids, resampling, and statistics.',
    itk: 'The Filtering module group.',
    features: [
      'Rescale, window, threshold, arithmetic, mask',
      'Gaussian (sigma in millimetres), mean, median, gradient, Laplacian',
      'Crop, pad, flip, shrink, slice, projection, resample, tile, warp',
      'Recursive Gaussian, Canny, Hessian measures, anisotropic diffusion'
    ],
    example: `let windowed = itk_filter::intensity_window(&image, 40.0, 80.0, 0u8, 255u8)?;`
  },
  {
    slug: 'itk-segmentation',
    summary: 'Thresholds, morphology, region growing, watershed, distances, labels, and FFT.',
    itk: 'OtsuThreshold, ConnectedComponent, ConnectedThreshold, binary morphology.',
    features: [
      'Labels ordered from largest object to smallest',
      'Erode, dilate, open, close, fill holes',
      'Dice and Jaccard for each label',
      'Grayscale morphology, distance maps, label statistics, deconvolution'
    ],
    example: `let (mask, _threshold) = itk_segmentation::otsu(&image, 256)?;
let parts = itk_segmentation::connected_components(&mask, Default::default())?;`
  },
  {
    slug: 'itk-registration',
    summary: 'Registration across resolution levels, with mutual information.',
    itk: 'The version 4 registration framework, much reduced.',
    features: [
      'Mean squares, correlation, and Mattes mutual information metrics',
      'Regular-step gradient descent, steps in millimetres',
      'Writes ITK .tfm files through itk-io'
    ],
    example: `let result = itk_registration::register(&fixed, &moving, &Default::default())?;
println!("{:?}", result.transform.parameters());`
  },
  {
    slug: 'itk-fake',
    summary: 'Synthetic phantoms with ground-truth labels. No patient data.',
    itk: 'The image sources used in ITK tests and examples.',
    features: [
      'Head CT, chest CT, Shepp-Logan, sphere, checkerboard',
      'Seeded: equal input gives equal output'
    ],
    example: `let phantom = itk_fake::head_ct([128, 128, 64], 3.0, 1)?;`
  },
  {
    slug: 'itk-cli',
    summary: 'The command line, as a library and the itk-cli binary.',
    itk: 'Command line use of ITK pipelines.',
    features: ['The same command that cargo install itk installs as itk'],
    example: `itk_cli::run_from(["itk", "info", "head.nii.gz"], &mut std::io::stdout())?;`
  }
];
