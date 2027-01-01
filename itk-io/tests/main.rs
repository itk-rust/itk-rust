//! Tests of `itk-io`.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

use std::path::PathBuf;

use itk_core::transform::Affine;
use itk_core::{AnyImage, Geometry, Image, PixelType};
use itk_io::{WriteOptions, read, write, write_with};

/// A fresh directory that is removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("itk-io-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn oblique(size: &[usize]) -> Geometry {
    let n = size.len();
    let (s, c) = 0.25f64.sin_cos();
    let mut direction = vec![0.0; n * n];
    for i in 0..n {
        direction[i * n + i] = 1.0;
    }
    direction[0] = c;
    direction[1] = -s;
    direction[n] = s;
    direction[n + 1] = c;
    Geometry::new(size)
        .unwrap()
        .with_spacing(&[0.75, 1.25, 2.5, 1.0][..n])
        .unwrap()
        .with_origin(&[-12.5, 30.0, 7.25, 0.0][..n])
        .unwrap()
        .with_direction(&direction)
        .unwrap()
}

fn assert_same(a: &AnyImage, b: &AnyImage, what: &str) {
    assert_eq!(a.pixel_type(), b.pixel_type(), "{what}");
    let (g, h) = (a.geometry(), b.geometry());
    assert_eq!(g.size(), h.size(), "{what}");
    let close = |x: &[f64], y: &[f64]| x.iter().zip(y).all(|(x, y)| (x - y).abs() < 1e-5);
    assert!(
        close(g.spacing(), h.spacing()),
        "{what}: {:?} {:?}",
        g.spacing(),
        h.spacing()
    );
    assert!(
        close(g.origin(), h.origin()),
        "{what}: {:?} {:?}",
        g.origin(),
        h.origin()
    );
    assert!(
        close(&g.direction(), &h.direction()),
        "{what}: {:?} {:?}",
        g.direction(),
        h.direction()
    );
    assert_eq!(a.cast::<f64>().data(), b.cast::<f64>().data(), "{what}");
}

#[test]
fn volumes_round_trip_in_every_format_and_pixel_type() {
    let scratch = Scratch::new("roundtrip");
    let types = [
        PixelType::U8,
        PixelType::I8,
        PixelType::U16,
        PixelType::I16,
        PixelType::U32,
        PixelType::I32,
        PixelType::F32,
        PixelType::F64,
    ];
    for size in [&[5, 4][..], &[5, 4, 3], &[5, 4, 3, 2]] {
        let source: AnyImage = Image::from_fn(oblique(size), |i| {
            (i[0] + 5 * i[1] + 20 * i[2] + 60 * i[3]) as f64
        })
        .unwrap()
        .into();
        for pixel_type in types {
            let image = source.cast_to(pixel_type);
            for (name, compress) in [
                ("a.nii", false),
                ("a.nii.gz", false),
                ("a.nrrd", false),
                ("b.nrrd", true),
                ("a.mha", false),
                ("b.mha", true),
                ("c.mhd", false),
                ("d.mhd", true),
            ] {
                let path = scratch.file(name);
                write_with(&path, &image, WriteOptions { compress }).unwrap();
                let what = format!("{name} {size:?} {pixel_type}");
                assert_same(&image, &read(&path).unwrap(), &what);
            }
        }
    }
    let leftovers = std::fs::read_dir(&scratch.0)
        .unwrap()
        .filter(|e| {
            e.as_ref()
                .unwrap()
                .path()
                .to_string_lossy()
                .ends_with(".partial")
        })
        .count();
    assert_eq!(leftovers, 0);
}

#[test]
fn nifti_is_stored_in_ras() {
    let scratch = Scratch::new("ras");
    let geometry = Geometry::new(&[2, 2, 2])
        .unwrap()
        .with_origin(&[10.0, 20.0, 30.0])
        .unwrap();
    let path = scratch.file("a.nii");
    write(&path, &Image::filled(geometry, 1u8).unwrap().into()).unwrap();
    let bytes = std::fs::read(path).unwrap();
    let float = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    // srow_x = (-1, 0, 0, -10): LPS x = +10 is RAS x = -10.
    // srow_x starts at 280, srow_y at 296, srow_z at 312; the fourth value of
    // each row is the translation.
    assert_eq!([float(280), float(292)], [-1.0, -10.0]);
    assert_eq!([float(300), float(308)], [-1.0, -20.0]);
    assert_eq!([float(320), float(324)], [1.0, 30.0]);
}

#[test]
fn nifti_qform_alone_gives_the_same_geometry_as_sform() {
    let scratch = Scratch::new("qform");
    let path = scratch.file("a.nii");
    // Includes a reflected grid, which needs qfac = -1.
    for z in [1.0, -1.0] {
        let geometry = oblique(&[3, 3, 3])
            .with_direction(&{
                let mut d = oblique(&[3, 3, 3]).direction();
                d[8] = z;
                d
            })
            .unwrap();
        let image: AnyImage = Image::filled(geometry, 5i16).unwrap().into();
        write(&path, &image).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[254] = 0; // sform_code
        std::fs::write(&path, bytes).unwrap();
        assert_same(&image, &read(&path).unwrap(), "qform");
    }
}

#[test]
fn nifti_intensity_scaling_is_applied() {
    let scratch = Scratch::new("scale");
    let path = scratch.file("a.nii");
    let image = Image::filled(Geometry::new(&[2, 2]).unwrap(), 10i16).unwrap();
    write(&path, &image.into()).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[112..116].copy_from_slice(&2.0f32.to_le_bytes());
    bytes[116..120].copy_from_slice(&(-1024.0f32).to_le_bytes());
    std::fs::write(&path, bytes).unwrap();
    let back = read(&path).unwrap();
    assert_eq!(back.pixel_type(), PixelType::F32);
    assert_eq!(back.cast::<f32>().data(), [-1004.0; 4]);
}

#[test]
fn png_round_trips_and_refuses_what_it_cannot_hold() {
    let scratch = Scratch::new("png");
    let path = scratch.file("a.png");
    for image in [
        AnyImage::from(Image::from_fn(Geometry::new(&[7, 3]).unwrap(), |i| i[0] as u8).unwrap()),
        AnyImage::from(
            Image::from_fn(Geometry::new(&[7, 3]).unwrap(), |i| 900 * i[0] as u16).unwrap(),
        ),
    ] {
        write(&path, &image).unwrap();
        assert_same(&image, &read(&path).unwrap(), "png");
    }
    let float = Image::filled(Geometry::new(&[2, 2]).unwrap(), 1.0f32).unwrap();
    assert!(write(&path, &float.into()).is_err());
    let volume = Image::filled(Geometry::new(&[2, 2, 2]).unwrap(), 1u8).unwrap();
    assert!(write(&path, &volume.into()).is_err());
}

#[test]
fn hostile_and_broken_files_are_errors() {
    let scratch = Scratch::new("hostile");
    let header = |extra: &str| {
        format!("ObjectType = Image\nNDims = 2\nDimSize = 4 4\nElementType = MET_UCHAR\n{extra}")
    };
    for (name, contents) in [
        ("truncated.mha", header("ElementDataFile = LOCAL\nabc")),
        ("escape.mhd", header("ElementDataFile = ../secret\n")),
        ("absolute.mhd", header("ElementDataFile = /etc/hosts\n")),
        ("huge.mha", "NDims = 3\nDimSize = 99999999 99999999 99999999\nElementType = MET_UCHAR\nElementDataFile = LOCAL\n".into()),
        ("big.mha", "NDims = 3\nDimSize = 4000 4000 4000\nElementType = MET_DOUBLE\nElementDataFile = LOCAL\nx".into()),
        ("endless.nrrd", format!("NRRD0004\n{}", "#".repeat(100_000))),
        ("junk.nrrd", "hello".into()),
        ("junk.nii", "hello".into()),
        ("junk.png", "hello".into()),
        ("junk.xyz", "hello".into()),
    ] {
        let path = scratch.file(name);
        std::fs::write(&path, contents).unwrap();
        assert!(read(&path).is_err(), "{name}");
    }
}

#[test]
fn nrrd_ascii_and_ras_are_read() {
    let scratch = Scratch::new("ascii");
    let path = scratch.file("a.nrrd");
    std::fs::write(
        &path,
        "NRRD0004\n# comment\ntype: short\ndimension: 3\nspace: right-anterior-superior\nsizes: 2 1 1\nspace directions: (2,0,0) (0,3,0) (0,0,4)\nencoding: ascii\nspace origin: (1,2,3)\n\n-5 7\n",
    )
    .unwrap();
    let image = read(&path).unwrap();
    assert_eq!(image.cast::<i16>().data(), [-5, 7]);
    assert_eq!(image.geometry().origin(), [-1.0, -2.0, 3.0]);
    assert_eq!(image.geometry().spacing(), [2.0, 3.0, 4.0]);
    assert_eq!(image.geometry().direction_at(0, 0), -1.0);
}

/// A 2x2x1 NRRD of bytes with the given further header lines.
fn small_nrrd(scratch: &Scratch, fields: &str) -> itk_core::Result<AnyImage> {
    let path = scratch.file("small.nrrd");
    let header = "NRRD0004\ntype: uchar\ndimension: 3\nsizes: 2 2 1\nencoding: raw\n";
    std::fs::write(&path, format!("{header}{fields}\n\n\x01\x02\x03\x04")).unwrap();
    read(&path)
}

#[test]
fn nrrd_axis_mins_place_an_image_without_space_directions() {
    let scratch = Scratch::new("mins");
    let origin = |fields: &str| {
        let image = small_nrrd(&scratch, fields).unwrap();
        image.geometry().origin().to_vec()
    };
    // The same positions as ITK 5.4.8 reports.
    let spaced = "spacings: 2 3 4\naxis mins: 10 20 30";
    assert_eq!(origin(spaced), [11.0, 21.5, 32.0]);
    assert_eq!(
        origin(&format!("{spaced}\ncenters: node node node")),
        [10.0, 20.0, 30.0]
    );
    assert_eq!(origin("spacings: 2 3 4\naxismins: nan nan nan"), [0.0; 3]);
    assert_eq!(origin("axis mins: 10 20 30"), [0.0; 3]);
}

#[test]
fn nrrd_headers_that_cannot_be_placed_exactly_are_refused() {
    let scratch = Scratch::new("unplaced");
    for fields in [
        "space: LPS\nspacings: 2 3 4",
        "space dimension: 3\nspacings: 2 3 4",
        "spacings: 2 3 4\nspace origin: (1,2,3)",
        "axis mins: 0 0 0\naxis maxs: 4 6 4",
        "kinds: vector domain domain",
        "kinds: RGB-color domain domain",
    ] {
        assert!(small_nrrd(&scratch, fields).is_err(), "{fields}");
    }
    assert!(small_nrrd(&scratch, "kinds: domain space time").is_ok());
}

#[test]
fn nifti_times_are_read_as_seconds() {
    let scratch = Scratch::new("time");
    let path = scratch.file("a.nii");
    let geometry = Geometry::new(&[2, 2, 2, 2])
        .unwrap()
        .with_spacing(&[1.0, 1.0, 1.0, 500.0])
        .unwrap()
        .with_origin(&[0.0, 0.0, 0.0, 250.0])
        .unwrap();
    write(&path, &Image::filled(geometry, 1u8).unwrap().into()).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[123] = 2 | 16; // millimetres and milliseconds
    std::fs::write(&path, bytes).unwrap();
    let back = read(&path).unwrap();
    assert_eq!(back.geometry().spacing(), [1.0, 1.0, 1.0, 0.5]);
    assert_eq!(back.geometry().origin(), [0.0, 0.0, 0.0, 0.25]);
}

#[test]
fn itk_transform_files_round_trip() {
    let scratch = Scratch::new("tfm");
    let path = scratch.file("t.tfm");
    let affine = Affine::centered(&[0.0, -1.0, 1.0, 0.0], &[3.0, 4.0], &[10.0, 20.0]).unwrap();
    itk_io::transform_file::write(&path, &affine).unwrap();
    assert_eq!(itk_io::transform_file::read(&path).unwrap(), affine);
}
