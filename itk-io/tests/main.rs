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
fn a_path_that_is_a_word_of_the_message_is_still_named() {
    // "No such file or directory" holds the word, and does not name the path.
    for name in ["file", "directory"] {
        let error = read(name).unwrap_err().to_string();
        assert!(error.starts_with(&format!("{name}: ")), "{error}");
    }
}

#[test]
fn a_direction_must_be_finite() {
    let geometry = Geometry::new(&[2, 2]).unwrap();
    for bad in [f64::INFINITY, f64::NAN] {
        assert!(
            geometry
                .clone()
                .with_direction(&[bad, 0.0, 0.0, 1.0])
                .is_err()
        );
    }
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
fn an_error_from_the_system_names_the_file() {
    let scratch = Scratch::new("named");
    for name in ["absent.nii.gz", "absent-directory"] {
        let path = scratch.file(name);
        let itk_core::Error::Io(e) = read(&path).unwrap_err() else {
            panic!("expected an input/output error for {name}");
        };
        assert_eq!(e.kind(), std::io::ErrorKind::NotFound);
        assert!(e.to_string().contains(name), "{e}");
    }
    let image: AnyImage = Image::filled(Geometry::new(&[2, 2]).unwrap(), 0u8)
        .unwrap()
        .into();
    let error = write(scratch.file("no/such/a.nrrd"), &image).unwrap_err();
    assert!(error.to_string().contains("a.nrrd"), "{error}");
}

#[test]
fn axis_lengths_in_a_transform_matrix_become_spacing() {
    let scratch = Scratch::new("columns");
    let path = scratch.file("a.mha");
    let write_header = |matrix: &str| {
        let header = format!(
            "NDims = 2\nDimSize = 2 1\nElementSpacing = 3 5\nTransformMatrix = {matrix}\nElementType = MET_UCHAR\nElementDataFile = LOCAL\nab"
        );
        std::fs::write(&path, header).unwrap();
    };
    write_header("0 2 -1 0");
    let geometry = read(&path).unwrap().geometry().clone();
    assert_eq!(geometry.spacing(), [6.0, 5.0]);
    assert_eq!(geometry.direction(), [0.0, -1.0, 1.0, 0.0]);
    for matrix in ["inf 0 0 1", "nan 0 0 1", "0 0 0 1"] {
        write_header(matrix);
        assert!(read(&path).is_err(), "{matrix}");
    }
}

#[test]
fn a_nifti_line_turned_out_of_its_axis_keeps_its_geometry() {
    let scratch = Scratch::new("line");
    let path = scratch.file("a.nii");
    let image = Image::new(Geometry::new(&[3]).unwrap(), vec![1u8, 2, 3]).unwrap();
    write(&path, &image.into()).unwrap();
    // Turn the first sform column from x towards y.
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[280..284].copy_from_slice(&(-0.6f32).to_le_bytes());
    bytes[296..300].copy_from_slice(&(-0.8f32).to_le_bytes());
    std::fs::write(&path, bytes).unwrap();
    let back = read(&path).unwrap();
    assert_eq!(back.geometry().size(), [3, 1, 1]);
    assert!((back.geometry().direction_at(0, 0) - 0.6).abs() < 1e-6);
    assert!((back.geometry().direction_at(1, 0) - 0.8).abs() < 1e-6);
}

#[test]
fn nifti_refuses_geometry_it_cannot_hold() {
    let scratch = Scratch::new("single");
    let path = scratch.file("a.nii");
    for geometry in [
        Geometry::new(&[2, 2]).unwrap().with_origin(&[1e39, 0.0]),
        Geometry::new(&[2, 2]).unwrap().with_spacing(&[1e-46, 1.0]),
        Geometry::new(&[2, 2]).unwrap().with_spacing(&[1e39, 1.0]),
    ] {
        let image = Image::new(geometry.unwrap(), vec![0u8; 4]).unwrap();
        assert!(write(&path, &image.into()).is_err());
        assert!(!path.exists());
    }
}

#[test]
fn png_keeps_very_large_and_small_spacing() {
    let scratch = Scratch::new("extreme");
    let path = scratch.file("a.png");
    let geometry = Geometry::new(&[2, 2])
        .unwrap()
        .with_spacing(&[1e300, 1.5e-300])
        .unwrap();
    let image: AnyImage = Image::new(geometry, vec![0u8; 4]).unwrap().into();
    write(&path, &image).unwrap();
    assert_eq!(read(&path).unwrap(), image);
}

#[test]
fn a_png_cannot_claim_more_pixels_than_it_could_hold() {
    let scratch = Scratch::new("claim");
    let path = scratch.file("a.png");
    let image = Image::new(Geometry::new(&[4, 4]).unwrap(), vec![0u8; 16]).unwrap();
    write(&path, &image.into()).unwrap();
    // Declare 16384 rows of 16384, and correct the header's checksum.
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[16..20].copy_from_slice(&16384u32.to_be_bytes());
    bytes[20..24].copy_from_slice(&16384u32.to_be_bytes());
    let mut crc = flate2::Crc::new();
    crc.update(&bytes[12..29]);
    bytes[29..33].copy_from_slice(&crc.sum().to_be_bytes());
    std::fs::write(&path, bytes).unwrap();
    let error = read(&path).unwrap_err().to_string();
    assert!(error.contains("truncated"), "{error}");
}

#[test]
fn a_missing_data_file_is_named() {
    let scratch = Scratch::new("detached");
    for (name, header) in [
        (
            "a.mhd",
            "NDims = 2\nDimSize = 2 2\nElementType = MET_UCHAR\nElementDataFile = gone.raw\n",
        ),
        (
            "a.nhdr",
            "NRRD0004\ntype: uchar\ndimension: 2\nsizes: 2 2\nencoding: raw\ndata file: gone.raw\n",
        ),
    ] {
        let path = scratch.file(name);
        std::fs::write(&path, header).unwrap();
        let error = read(&path).unwrap_err().to_string();
        assert!(error.contains("gone.raw"), "{error}");
    }
}

#[test]
fn png_keeps_the_spacing_as_itk_does() {
    let scratch = Scratch::new("pngspacing");
    let path = scratch.file("a.png");
    let geometry = Geometry::new(&[3, 2])
        .unwrap()
        .with_spacing(&[0.5, 0.25])
        .unwrap();
    let image: AnyImage = Image::filled(geometry, 7u8).unwrap().into();
    write(&path, &image).unwrap();
    assert_eq!(read(&path).unwrap(), image);
    // A chunk that gives no usable spacing is ignored, as ITK does.
    let bytes = std::fs::read(&path).unwrap();
    let at = bytes.windows(4).position(|w| w == b"sCAL").unwrap();
    let length = u32::from_be_bytes(bytes[at - 4..at].try_into().unwrap()) as usize;
    let replaced = |data: &[u8], break_checksum: bool| {
        let mut chunk = b"sCAL".to_vec();
        chunk.extend_from_slice(data);
        let mut crc = flate2::Crc::new();
        crc.update(&chunk);
        let mut out = bytes[..at - 4].to_vec();
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(&chunk);
        out.extend_from_slice(&(crc.sum() ^ u32::from(break_checksum)).to_be_bytes());
        out.extend_from_slice(&bytes[at + 4 + length + 4..]);
        std::fs::write(&path, out).unwrap();
        read(&path).unwrap().geometry().spacing().to_vec()
    };
    assert_eq!(replaced(b"\x012\x004", false), [2.0, 4.0]);
    assert_eq!(replaced(b"\x012\x004", true), [1.0, 1.0]);
    for unusable in [
        &b"\x01-2\x004"[..],
        b"\x012\x000",
        b"\x012",
        b"\x012\x004\x00",
        b"\x002\x004",
        b"\x012\x001e-320",
        b"",
    ] {
        assert_eq!(replaced(unusable, false), [1.0, 1.0], "{unusable:?}");
    }
}

#[test]
fn only_grayscale_png_is_decoded() {
    let scratch = Scratch::new("colourpng");
    let path = scratch.file("a.png");
    let image = Image::new(Geometry::new(&[4, 4]).unwrap(), vec![0u8; 16]).unwrap();
    write(&path, &image.into()).unwrap();
    // Call it a palette image, and correct the header's checksum.
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[25] = 3;
    let mut crc = flate2::Crc::new();
    crc.update(&bytes[12..29]);
    bytes[29..33].copy_from_slice(&crc.sum().to_be_bytes());
    std::fs::write(&path, bytes).unwrap();
    let error = read(&path).unwrap_err().to_string();
    assert!(error.contains("a.png"), "{error}");
}

#[test]
fn a_malformed_file_is_named() {
    let scratch = Scratch::new("malformed");
    let tfm = scratch.file("bad.tfm");
    std::fs::write(&tfm, "nonsense").unwrap();
    let error = itk_io::transform_file::read(&tfm).unwrap_err().to_string();
    assert_eq!(error.matches("bad.tfm").count(), 1, "{error}");
    let path = scratch.file("short.mha");
    let header = "NDims = 2\nDimSize = 4 4\nElementType = MET_UCHAR\nElementDataFile = LOCAL\nab";
    std::fs::write(&path, header).unwrap();
    let error = read(&path).unwrap_err().to_string();
    assert!(error.contains("truncated"), "{error}");
    assert_eq!(error.matches("short.mha").count(), 1, "{error}");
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
    // One component is not a vector.
    assert!(small_nrrd(&scratch, "kinds: domain domain scalar").is_ok());
    assert!(small_nrrd(&scratch, "kinds: scalar domain domain").is_err());
}

#[test]
fn nrrd_words_are_read_in_either_case() {
    let scratch = Scratch::new("case");
    let path = scratch.file("a.nrrd");
    let mut bytes = b"NRRD0005\ntype: SHORT\ndimension: 1\nsizes: 2\nspacings: 2\naxis mins: 4\ncenterings: NODE\nendian: BIG\nencoding: Raw\n\n".to_vec();
    bytes.extend_from_slice(&[0, 5, 0, 7]);
    std::fs::write(&path, bytes).unwrap();
    let image = read(&path).unwrap();
    assert_eq!(image.cast::<i16>().data(), [5, 7]);
    assert_eq!(image.geometry().origin(), [4.0]);
    let middle =
        "NRRD0005\ntype: short\ndimension: 1\nsizes: 2\nendian: middle\nencoding: raw\n\nabcd";
    std::fs::write(&path, middle).unwrap();
    assert!(read(&path).is_err());
}

#[test]
fn nrrd_header_lines_are_not_passed_over() {
    let scratch = Scratch::new("lines");
    let directions = "space: LPS\nspace directions: (2,0,0) (0,3,0) (0,0,4)";
    for fields in [
        "spacings 2 3 4",
        "spacing: 2 3 4",
        "spacings: 1 1 1\nspacings: 2 3 4",
        &format!("{directions}\nspacings: 2 3 4"),
        &format!("{directions}\naxis mins: 1 2 3"),
    ] {
        assert!(small_nrrd(&scratch, fields).is_err(), "{fields}");
    }
    // Comments and key/value pairs are not fields, and "nan" says nothing.
    let spare = format!("# a: b\nmy key:=value\n{directions}\nspacings: nan nan nan");
    let image = small_nrrd(&scratch, &spare).unwrap();
    assert_eq!(image.geometry().spacing(), [2.0, 3.0, 4.0]);
}

#[test]
fn metaimage_separators_and_booleans_are_read_as_metaio_does() {
    let scratch = Scratch::new("metaio");
    let path = scratch.file("a.mha");
    let small = |fields: &str| {
        let header = format!("NDims = 2\nDimSize = 2 1\nElementType = MET_SHORT\n{fields}\n");
        let mut bytes = (header + "ElementDataFile = LOCAL\n").into_bytes();
        bytes.extend_from_slice(&[0, 5, 0, 7]);
        std::fs::write(&path, bytes).unwrap();
        read(&path)
    };
    for truth in ["True", "T", "1"] {
        let image = small(&format!(
            "ElementByteOrderMSB = {truth}\nElementSpacing: 2 3\nOffset :4 5"
        ))
        .unwrap();
        assert_eq!(image.cast::<i16>().data(), [5, 7], "{truth}");
        assert_eq!(image.geometry().spacing(), [2.0, 3.0]);
        assert_eq!(image.geometry().origin(), [4.0, 5.0]);
    }
    // Text data, and a field that cannot be read.
    for fields in ["BinaryData = 0", "ElementSpacing 2 3", "Offset 4 5"] {
        assert!(small(fields).is_err(), "{fields}");
    }
    // ITK writes a metadata value of several lines as it is.
    let spread = "ElementByteOrderMSB = True\nnote = first line\nsecond line\n\n# third";
    assert_eq!(small(spread).unwrap().cast::<i16>().data(), [5, 7]);
    // Such a line may well begin with a word that is also a field's name.
    for line in ["Position supine", "Orientation axial view", "Rotation"] {
        let spread = format!("ElementByteOrderMSB = True\nnote = patient\n{line}");
        assert!(small(&spread).is_ok(), "{line}");
    }
    assert!(small("CompressedData True").is_err());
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
fn rigid_transform_files_from_itk_are_read() {
    let scratch = Scratch::new("rigid");
    let path = scratch.file("t.tfm");
    let read_transform = |name: &str, parameters: &str, fixed: &str| {
        let text = format!(
            "#Insight Transform File V1.0\n#Transform 0\nTransform: {name}\nParameters: {parameters}\nFixedParameters: {fixed}\n"
        );
        std::fs::write(&path, text).unwrap();
        itk_io::transform_file::read(&path)
    };
    let near = |a: [f64; 4], b: [f64; 3]| {
        let point = [a[0], a[1], a[2], 0.0];
        assert!(
            (0..3).all(|k| (point[k] - b[k]).abs() < 1e-9),
            "{a:?} {b:?}"
        );
    };
    // A quarter turn about z through (1, 0, 0), then a step along z.
    let quarter = std::f64::consts::FRAC_PI_2.to_string();
    let euler = read_transform(
        "Euler3DTransform_double_3_3",
        &format!("0 0 {quarter} 0 0 5"),
        "1 0 0 0",
    )
    .unwrap();
    near(euler.apply(&[2.0, 0.0, 0.0, 0.0]), [1.0, 1.0, 5.0]);
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let versor = read_transform(
        "VersorRigid3DTransform_double_3_3",
        &format!("0 0 {half} 0 0 5"),
        "1 0 0",
    )
    .unwrap();
    near(versor.apply(&[2.0, 0.0, 0.0, 0.0]), [1.0, 1.0, 5.0]);
    // Quarter turns about x and y do not commute: the fourth parameter decides.
    let turns = format!("{quarter} {quarter} 0 0 0 0");
    let zxy = read_transform("Euler3DTransform_double_3_3", &turns, "0 0 0").unwrap();
    let zyx = read_transform("Euler3DTransform_double_3_3", &turns, "0 0 0 1").unwrap();
    near(zxy.apply(&[1.0, 0.0, 0.0, 0.0]), [0.0, 1.0, 0.0]);
    near(zyx.apply(&[1.0, 0.0, 0.0, 0.0]), [0.0, 0.0, -1.0]);
    let flat = read_transform(
        "Euler2DTransform_double_2_2",
        &format!("{quarter} 0 0"),
        "0 0",
    );
    assert_eq!(flat.unwrap().ndim, 2);
    assert!(read_transform("IdentityTransform_double_3_3", "", "").is_ok());
    assert!(read_transform("Euler3DTransform_double_2_2", "0 0 0", "0 0").is_err());
    assert!(read_transform("VersorRigid3DTransform_double_3_3", "1 1 0 0 0 0", "0 0 0").is_err());
}

#[test]
fn itk_transform_files_round_trip() {
    let scratch = Scratch::new("tfm");
    let path = scratch.file("t.tfm");
    let affine = Affine::centered(&[0.0, -1.0, 1.0, 0.0], &[3.0, 4.0], &[10.0, 20.0]).unwrap();
    itk_io::transform_file::write(&path, &affine).unwrap();
    assert_eq!(itk_io::transform_file::read(&path).unwrap(), affine);
}
