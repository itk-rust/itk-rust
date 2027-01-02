//! Tests of the formats in `itk_io::formats`, including hostile input.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

use std::path::{Path, PathBuf};

use itk_core::{AnyImage, Geometry, Image, PixelType};
use itk_io::formats::series;
use itk_io::formats::transforms::{self, TransformRecord};
use itk_io::{WriteOptions, read, write};

/// A fresh directory that is removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("itk-io-formats-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn with(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.file(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn image(size: &[usize], spacing: &[f64], origin: &[f64], pixel_type: PixelType) -> AnyImage {
    let geometry = Geometry::new(size)
        .unwrap()
        .with_spacing(spacing)
        .unwrap()
        .with_origin(origin)
        .unwrap();
    let source: AnyImage = Image::from_fn(geometry, |i| {
        ((i[0] + 7 * i[1] + 35 * i[2] + 105 * i[3]) % 120) as f64
    })
    .unwrap()
    .into();
    source.cast_to(pixel_type)
}

fn assert_same(a: &AnyImage, b: &AnyImage, what: &str) {
    assert_eq!(a.pixel_type(), b.pixel_type(), "{what}");
    let (g, h) = (a.geometry(), b.geometry());
    assert_eq!(g.size(), h.size(), "{what}");
    let close = |x: &[f64], y: &[f64]| x.iter().zip(y).all(|(x, y)| (x - y).abs() < 1e-5);
    assert!(close(g.spacing(), h.spacing()), "{what}: {g:?} {h:?}");
    assert!(close(g.origin(), h.origin()), "{what}: {g:?} {h:?}");
    assert!(close(&g.direction(), &h.direction()), "{what}: {g:?} {h:?}");
    assert_eq!(a.cast::<f64>().data(), b.cast::<f64>().data(), "{what}");
}

use PixelType::{F32, F64, I8, I16, I32, U8, U16, U32};

const ALL: [PixelType; 8] = [U8, I8, U16, I16, U32, I32, F32, F64];

/// Every format, the pixel types it holds, and the dimensions that keep their
/// shape.
const FORMATS: [(&str, &[PixelType], &[usize]); 9] = [
    ("a.hdr", &ALL, &[2, 3, 4]),
    ("a.img.gz", &ALL, &[2, 3, 4]),
    ("a.vtk", &ALL, &[2, 3]),
    ("a.mrc", &[U8, U16, I16, F32], &[3]),
    ("a.gipl", &[U8, I8, U16, I16, F32, F64], &[3, 4]),
    ("a.gipl.gz", &[U8, I8, U16, I16, F32, F64], &[3, 4]),
    ("a.bmp", &[U8], &[2]),
    ("a.pic", &[U8, U16], &[2, 3]),
    ("a.spr", &[I8, I16, F32], &[2, 3, 4]),
];

fn sample(name: &str, n: usize, pixel_type: PixelType) -> AnyImage {
    let size = [5, 4, 3, 2];
    let (spacing, origin) = match name {
        "a.bmp" => ([1.0; 4], [0.0; 4]),
        "a.pic" => ([0.375; 4], [0.0; 4]),
        _ => ([0.75, 1.25, 2.5, 1.0], [-12.5, 30.0, 7.25, 2.0]),
    };
    image(&size[..n], &spacing[..n], &origin[..n], pixel_type)
}

#[test]
fn images_round_trip_in_every_format_and_pixel_type() {
    let scratch = Scratch::new("roundtrip");
    for (name, types, dimensions) in FORMATS {
        for &n in dimensions {
            for &pixel_type in types {
                let path = scratch.file(name);
                let source = sample(name, n, pixel_type);
                write(&path, &source).unwrap();
                let what = format!("{name} {n}D {pixel_type}");
                assert_same(&source, &read(&path).unwrap(), &what);
            }
        }
    }
}

#[test]
fn a_format_refuses_what_it_cannot_hold() {
    let scratch = Scratch::new("refuse");
    for (name, types, _) in FORMATS {
        let n = if name == "a.mrc" { 3 } else { 2 };
        for pixel_type in ALL {
            if !types.contains(&pixel_type) {
                let path = scratch.file(name);
                assert!(
                    write(&path, &sample(name, n, pixel_type)).is_err(),
                    "{name} {pixel_type}"
                );
                assert!(!path.exists(), "{name}");
            }
        }
    }
    // Formats with no direction refuse an oblique image.
    let (s, c) = 0.25f64.sin_cos();
    let geometry = Geometry::new(&[3, 3, 3])
        .unwrap()
        .with_direction(&[c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0])
        .unwrap();
    let oblique: AnyImage = Image::filled(geometry, 1i16).unwrap().into();
    for name in ["a.vtk", "a.mrc", "a.gipl", "a.spr"] {
        assert!(write(scratch.file(name), &oblique).is_err(), "{name}");
    }
}

/// Reading `path` after each change must return, without a panic.
fn survives_damage(path: &Path, header: usize, binary: bool) {
    let good = std::fs::read(path).unwrap();
    // Every truncation of a binary file is an error.
    for length in 0..good.len() {
        std::fs::write(path, &good[..length]).unwrap();
        let result = read(path);
        assert!(!binary || result.is_err(), "{path:?} cut to {length}");
    }
    for at in 0..good.len().min(header) {
        for value in [0x00, 0x01, 0x7f, 0x80, 0xff, b'9', b'-', b' '] {
            let mut bad = good.clone();
            bad[at] = value;
            std::fs::write(path, &bad).unwrap();
            let _ = read(path);
        }
    }
    std::fs::write(path, &good).unwrap();
}

#[test]
fn damaged_files_are_errors_not_panics() {
    let scratch = Scratch::new("damage");
    for (name, header, binary) in [
        ("a.vtk", 400, false),
        ("a.mrc", 256, true),
        ("a.gipl", 256, true),
        ("a.bmp", 80, true),
        ("a.pic", 76, true),
        ("a.spr", 200, false),
    ] {
        let n = if name == "a.mrc" { 3 } else { 2 };
        let pixel_type = if name == "a.spr" { I16 } else { U8 };
        let path = scratch.file(name);
        write(&path, &sample(name, n, pixel_type)).unwrap();
        survives_damage(&path, header, binary);
    }
    // The four bytes after a NIfTI header may be left out.
    let pair = scratch.file("p.hdr");
    write(&pair, &sample("a.hdr", 3, I16)).unwrap();
    survives_damage(&pair, 352, false);
    let good = std::fs::read(&pair).unwrap();
    scratch.with("p.hdr", &good[..347]);
    assert!(read(&pair).is_err());
    scratch.with("p.hdr", &good);
    let pixels = std::fs::read(scratch.file("p.img")).unwrap();
    scratch.with("p.img", &pixels[..pixels.len() - 1]);
    assert!(read(&pair).is_err());
}

#[test]
fn headers_that_declare_too_much_are_errors() {
    let scratch = Scratch::new("oversized");
    let fails = |name: &str, bytes: &[u8]| {
        let path = scratch.with(name, bytes);
        assert!(read(&path).is_err(), "{name}");
    };

    let vtk = |dimensions: &str, points: &str, encoding: &str| {
        format!(
            "# vtk DataFile Version 3.0\nx\n{encoding}\nDATASET STRUCTURED_POINTS\nDIMENSIONS {dimensions}\nPOINT_DATA {points}\nSCALARS s double\nLOOKUP_TABLE default\n1 2 3\n"
        )
    };
    for encoding in ["ASCII", "BINARY"] {
        fails(
            "a.vtk",
            vtk("100000 100000 100", "1000000000000", encoding).as_bytes(),
        );
        fails(
            "a.vtk",
            vtk("4294967296 4294967296 4294967296", "1", encoding).as_bytes(),
        );
    }
    let mut long = b"# vtk DataFile Version 3.0\n".to_vec();
    long.resize(100_000, b'x');
    fails("a.vtk", &long);

    let mut mrc = [0u8; 1024];
    for at in [0, 4, 8, 28, 32, 36] {
        mrc[at..at + 4].copy_from_slice(&0x00ff_ffffu32.to_le_bytes());
    }
    mrc[12] = 2;
    for (at, value) in [(64, 1), (68, 2), (72, 3)] {
        mrc[at] = value;
    }
    mrc[212] = 0x44;
    fails("a.mrc", &mrc);
    mrc[92..96].copy_from_slice(&i32::MAX.to_le_bytes());
    fails("a.mrc", &mrc);

    let mut gipl = [0u8; 256];
    gipl[..8].fill(0xff);
    gipl[9] = 65;
    for axis in 0..4 {
        gipl[10 + 4 * axis..14 + 4 * axis].copy_from_slice(&1f32.to_be_bytes());
    }
    gipl[252..].copy_from_slice(&0xefff_e9b0u32.to_be_bytes());
    fails("a.gipl", &gipl);

    let mut bmp = b"BM".to_vec();
    bmp.resize(14, 0);
    bmp[10..14].copy_from_slice(&1078u32.to_le_bytes());
    for (width, height, compression) in [
        (1 << 14, 1 << 14, 0u32),
        (1 << 13, 1 << 13, 1),
        (i32::MAX, i32::MIN, 0),
    ] {
        let mut file = bmp.clone();
        for value in [
            40,
            width,
            height,
            0x0008_0001,
            compression as i32,
            0,
            0,
            0,
            0,
            0,
        ] {
            file.extend_from_slice(&i32::to_le_bytes(value));
        }
        file.resize(1078, 0);
        fails("a.bmp", &file);
    }

    let mut pic = [0u8; 76];
    for at in [0, 2, 4] {
        pic[at..at + 2].copy_from_slice(&32767u16.to_le_bytes());
    }
    pic[54..56].copy_from_slice(&12345u16.to_le_bytes());
    pic[64] = 1;
    pic[66..70].copy_from_slice(&1f32.to_le_bytes());
    fails("a.pic", &pic);

    scratch.with("a.sdt", &[0; 8]);
    for dim in ["100000 100000 100000", "0 1 1", "18446744073709551615 2 2"] {
        fails(
            "a.spr",
            format!("numDim: 3\ndim: {dim}\ndataType: REAL\n").as_bytes(),
        );
    }
    fails("a.spr", b"numDim: 99999999\ndim: 1\ndataType: REAL\n");
}

#[test]
fn stimulate_data_files_stay_beside_their_header() {
    let scratch = Scratch::new("stimulate");
    let header = |name: &str| {
        format!("numDim: 2\ndim: 2 1\ndataType: WORD\nstimFileName: {name}\n").into_bytes()
    };
    // LWORD is 32 bit, as ITK writes it, though ITK reads it as 16.
    scratch.with("long.sdt", &[0, 1, 0, 0, 0xff, 0xff, 0xff, 0xff]);
    let long = scratch.with("long.spr", b"numDim: 2\ndim: 2 1\ndataType: LWORD\n");
    let long = read(long).unwrap();
    assert_eq!(long.pixel_type(), I32);
    assert_eq!(long.cast::<i32>().data(), [65536, -1]);
    scratch.with("other.sdt", &[0, 1, 0, 2]);
    scratch.with("a.sdt", &[0, 3, 0, 4]);
    let pixels = |name: &str| {
        let path = scratch.with("a.spr", &header(name));
        read(path).map(|i| i.cast::<i16>().into_data())
    };
    assert_eq!(pixels("other.sdt").unwrap(), [1, 2]);
    // ITK records the path it wrote to; only the name counts.
    assert_eq!(pixels("/somewhere/else/a.sdt").unwrap(), [3, 4]);
    assert_eq!(pixels("../a.sdt").unwrap(), [3, 4]);
    for name in ["../other.sdt", "/etc/hosts"] {
        assert!(pixels(name).is_err(), "{name}");
    }
}

#[test]
fn a_series_keeps_the_place_of_every_slice() {
    let scratch = Scratch::new("series");
    let (s, c) = 0.25f64.sin_cos();
    let geometry = Geometry::new(&[5, 4, 3])
        .unwrap()
        .with_spacing(&[0.5, 0.75, 2.5])
        .unwrap()
        .with_origin(&[1.0, 2.0, 3.0])
        .unwrap()
        .with_direction(&[1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c])
        .unwrap();
    let volume: AnyImage = Image::from_fn(geometry, |i| (i[0] + 5 * i[1] + 20 * i[2]) as i16)
        .unwrap()
        .into();
    let names =
        series::numeric_file_names(scratch.file("s%03d.mha").to_str().unwrap(), 1, 3, 1).unwrap();
    assert!(names[0].ends_with("s001.mha"));
    series::write(&names, &volume, WriteOptions::default()).unwrap();
    assert_same(&volume, &series::read(&names).unwrap(), "series");

    // Backwards, the slices run the other way.
    let backwards: Vec<_> = names.iter().rev().collect();
    let read_back = series::read(&backwards).unwrap();
    assert!((read_back.geometry().direction_at(2, 2) + c).abs() < 1e-6);
    // A gap is an error.
    assert!(series::read(&[&names[0], &names[2], &names[1]]).is_err());
    assert!(series::write(&names[..2], &volume, WriteOptions::default()).is_err());
    assert!(series::read(&[] as &[PathBuf]).is_err());

    // Files of another type or size do not fit.
    let odd = scratch.file("odd.mha");
    write(&odd, &image(&[5, 4], &[0.5, 0.75], &[0.0, 0.0], U8)).unwrap();
    assert!(series::read(&[PathBuf::from(&names[0]), odd]).is_err());
}

#[test]
fn series_names_follow_printf() {
    let names = |format: &str| series::numeric_file_names(format, 8, 12, 4);
    assert_eq!(names("a%d").unwrap(), ["a8", "a12"]);
    assert_eq!(names("%03i%%").unwrap(), ["008%", "012%"]);
    assert_eq!(names("%-3u|").unwrap(), ["8  |", "12 |"]);
    assert_eq!(names("%+4d").unwrap(), ["  +8", " +12"]);
    for bad in ["a", "%s", "%d%d", "%999999d", "%", "%.2f"] {
        assert!(names(bad).is_err(), "{bad}");
    }
    assert!(series::numeric_file_names("%d", 0, u64::MAX, 1).is_err());
    assert!(series::numeric_file_names("%d", 0, 1, 0).is_err());
    let last = series::numeric_file_names("%d", u64::MAX, u64::MAX, 1).unwrap();
    assert_eq!(last.len(), 1);
}

#[test]
fn transforms_round_trip_in_text_and_matlab() {
    let scratch = Scratch::new("transforms");
    let records = vec![
        TransformRecord::new(
            "Euler3DTransform_double_3_3",
            vec![0.1, 0.2, 0.3, 4.0, 5.0, 6.0],
            vec![1.0, 2.0, 3.0, 0.0],
        ),
        TransformRecord::new(
            "TranslationTransform_float_3_3",
            vec![1.5, -2.5, 3.5],
            vec![],
        ),
    ];
    for name in ["a.tfm", "a.mat"] {
        let path = scratch.file(name);
        transforms::write(&path, &records).unwrap();
        assert_eq!(transforms::read(&path).unwrap(), records, "{name}");
        // Two transforms that are not a composite have no single map.
        assert!(transforms::to_affine(&records).is_err());

        let good = std::fs::read(&path).unwrap();
        for length in 0..good.len() {
            std::fs::write(&path, &good[..length]).unwrap();
            let _ = transforms::read(&path);
        }
        for at in 0..good.len() {
            for value in [0x00, 0x7f, 0xff, b'_', b'9'] {
                let mut bad = good.clone();
                bad[at] = value;
                std::fs::write(&path, &bad).unwrap();
                if let Ok(records) = transforms::read(&path) {
                    let _ = transforms::to_affine(&records);
                }
            }
        }
    }
    // A MATLAB matrix that claims more than the file holds.
    let mut huge = Vec::new();
    for word in [0i32, i32::MAX, i32::MAX, 0, 2] {
        huge.extend_from_slice(&word.to_le_bytes());
    }
    huge.extend_from_slice(b"a\0");
    assert!(transforms::read(scratch.with("a.mat", &huge)).is_err());
}

#[test]
fn vtk_text_and_lookup_tables() {
    let scratch = Scratch::new("vtk");
    let head = |encoding: &str| {
        format!(
            "# vtk DataFile Version 3.0\nx\n{encoding}\nDATASET STRUCTURED_POINTS\nDIMENSIONS 3 2 1\nSPACING -2 3 1\nPOINT_DATA 6\nSCALARS s short\n"
        )
    };
    let pixels = |bytes: &[u8]| {
        let path = scratch.with("a.vtk", bytes);
        read(path).map(|i| (i.cast::<i16>().into_data(), i.geometry().direction_at(0, 0)))
    };
    let want = (vec![1, -2, 3, 4, 5, 6], -1.0);
    for table in ["LOOKUP_TABLE default\n", "\nLOOKUP_TABLE default\n", ""] {
        let file = format!("{}{table}1 -2 3\n4 5 6\n", head("ASCII"));
        assert_eq!(pixels(file.as_bytes()).unwrap(), want, "{table:?}");
    }
    let mut binary = format!("{}\nLOOKUP_TABLE default\n", head("BINARY")).into_bytes();
    binary.extend([1i16, -2, 3, 4, 5, 6].iter().flat_map(|v| v.to_be_bytes()));
    assert_eq!(pixels(&binary).unwrap(), want);
    let mut no_table = head("BINARY").into_bytes();
    no_table.extend([0u8; 12]);
    assert!(pixels(&no_table).is_err());
    let bad = format!("{}LOOKUP_TABLE default\n1 2 3 4 5 40000\n", head("ASCII"));
    assert!(pixels(bad.as_bytes()).is_err());
}

#[test]
fn nhdr_keeps_its_data_beside_it() {
    let scratch = Scratch::new("nhdr");
    let source = image(&[5, 4, 3], &[0.75, 1.25, 2.5], &[1.0, 2.0, 3.0], I16);
    for (compress, data) in [(false, "a.raw"), (true, "a.raw.gz")] {
        let path = scratch.file("a.nhdr");
        itk_io::write_with(&path, &source, WriteOptions { compress }).unwrap();
        assert!(scratch.file(data).exists());
        assert_same(&source, &read(&path).unwrap(), data);
    }
    assert!(write(scratch.file("LIST.nhdr"), &source).is_err());
}

#[test]
fn a_versor_longer_than_one_is_refused() {
    let versor = |x: f64| {
        TransformRecord::new(
            "VersorTransform_double_3_3",
            vec![x, 0.0, 0.0],
            vec![0.0; 3],
        )
        .to_affine()
    };
    assert!(versor(1.0 + 1e-9).is_ok());
    assert!(versor(1.01).is_err());
    assert!(versor(f64::NAN).is_err());
}

#[test]
fn errors_name_the_file() {
    let scratch = Scratch::new("names");
    let message = |result: itk_core::Result<()>| result.unwrap_err().to_string();
    let broken = scratch.with("broken.tfm", b"nonsense");
    let read_transform = transforms::read(&broken).map(|_| ());
    assert!(message(read_transform).contains("broken.tfm"));
    // A missing data file is named, not only its header.
    let header = scratch.with("a.spr", b"numDim: 2\ndim: 2 1\ndataType: WORD\n");
    assert!(message(read(header).map(|_| ())).contains("a.sdt"));
    let pair = scratch.file("p.hdr");
    write(&pair, &sample("a.hdr", 2, I16)).unwrap();
    std::fs::remove_file(scratch.file("p.img")).unwrap();
    assert!(message(read(&pair).map(|_| ())).contains("p.img"));
}

#[test]
fn a_png_series_keeps_the_spacing_within_slices() {
    let scratch = Scratch::new("png");
    let volume = image(&[5, 4, 3], &[0.75, 1.25, 1.0], &[0.0; 3], U8);
    let names =
        series::numeric_file_names(scratch.file("s%d.png").to_str().unwrap(), 0, 2, 1).unwrap();
    series::write(&names, &volume, WriteOptions::default()).unwrap();
    assert_same(&volume, &series::read(&names).unwrap(), "png series");
}

#[test]
fn composites_apply_the_last_transform_first() {
    let records = [
        TransformRecord::new("CompositeTransform_double_2_2", vec![], vec![]),
        TransformRecord::new("ScaleTransform_double_2_2", vec![2.0, 2.0], vec![0.0, 0.0]),
        TransformRecord::new("TranslationTransform_double_2_2", vec![1.0, 0.0], vec![]),
    ];
    let affine = transforms::to_affine(&records).unwrap();
    assert_eq!(affine.apply(&[1.0, 1.0, 0.0, 0.0])[..2], [4.0, 2.0]);
    let unknown = TransformRecord::new("BSplineTransform_double_2_2_2", vec![0.0; 18], vec![]);
    assert!(unknown.to_affine().is_err());
}
