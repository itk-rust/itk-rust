//! Tests of `itk-dicom`.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

use std::path::PathBuf;

use itk_core::{AnyImage, Geometry, Image};
use itk_dicom::{SeriesInfo, read_file, read_series, write_series};

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("itk-dicom-{name}-{}", std::process::id()));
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

fn volume(z_size: usize) -> Image<i16> {
    let (s, c) = 0.3f64.sin_cos();
    let geometry = Geometry::new(&[6, 5, z_size])
        .unwrap()
        .with_spacing(&[0.5, 0.75, 2.5])
        .unwrap()
        .with_origin(&[-100.0, 20.0, 5.0])
        .unwrap()
        .with_direction(&[c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0])
        .unwrap();
    Image::from_fn(geometry, |i| (i[0] + 10 * i[1] + 100 * i[2]) as i16 - 200).unwrap()
}

#[test]
fn a_series_round_trips_with_its_geometry() {
    let scratch = Scratch::new("series");
    let image = volume(4);
    write_series(&scratch.0, &image, &SeriesInfo::default()).unwrap();
    // Files that are not DICOM are ignored.
    std::fs::write(scratch.0.join("notes.txt"), "hello").unwrap();
    let AnyImage::I16(back) = read_series(&scratch.0, None).unwrap() else {
        panic!("expected i16");
    };
    assert_eq!(back.data(), image.data());
    let (a, b) = (image.geometry(), back.geometry());
    assert_eq!(a.size(), b.size());
    for (x, y) in a
        .spacing()
        .iter()
        .chain(a.origin())
        .zip(b.spacing().iter().chain(b.origin()))
    {
        assert!((x - y).abs() < 1e-4, "{x} {y}");
    }
    for (x, y) in a.direction().iter().zip(b.direction()) {
        assert!((x - y).abs() < 1e-4, "{x} {y}");
    }
}

#[test]
fn one_file_is_one_slice() {
    let scratch = Scratch::new("single");
    write_series(&scratch.0, &volume(2), &SeriesInfo::default()).unwrap();
    let one = read_file(scratch.0.join("slice00002.dcm")).unwrap();
    assert_eq!(one.geometry().size(), [6, 5, 1]);
    assert!((one.geometry().origin()[2] - 7.5).abs() < 1e-4);
}

#[test]
fn a_missing_slice_is_an_error_not_a_wrong_volume() {
    let scratch = Scratch::new("gap");
    write_series(&scratch.0, &volume(4), &SeriesInfo::default()).unwrap();
    std::fs::remove_file(scratch.0.join("slice00002.dcm")).unwrap();
    let error = read_series(&scratch.0, None).unwrap_err().to_string();
    assert!(error.contains("uneven slice spacing"), "{error}");
}

/// A stack of axial slices 5 mm apart, each moved `lean` degrees to one side
/// of the slice normal.
fn leaning(scratch: &Scratch, lean: f64) -> itk_core::Result<itk_core::AnyImage> {
    use dicom_core::{DataElement, PrimitiveValue, VR};
    use dicom_dictionary_std::tags;
    let geometry = itk_core::Geometry::new(&[2, 2, 20])
        .unwrap()
        .with_spacing(&[1.0, 1.0, 5.0])
        .unwrap();
    let image = itk_core::Image::filled(geometry, 0i16).unwrap();
    write_series(&scratch.0, &image, &SeriesInfo::default()).unwrap();
    for entry in std::fs::read_dir(&scratch.0).unwrap() {
        let path = entry.unwrap().path();
        let mut object = dicom_object::open_file(&path).unwrap();
        let position = object.element(tags::IMAGE_POSITION_PATIENT).unwrap();
        let z: f64 = position.to_multi_float64().unwrap()[2];
        let y = z * lean.to_radians().tan();
        object.put(DataElement::new(
            tags::IMAGE_POSITION_PATIENT,
            VR::DS,
            PrimitiveValue::from(format!("0\\{y:.4}\\{z}")),
        ));
        object.write_to_file(&path).unwrap();
    }
    read_series(&scratch.0, None)
}

#[test]
fn a_gantry_tilt_is_refused_however_small() {
    for lean in [0.5, 2.0, -2.0, 20.0] {
        let scratch = Scratch::new("tilt");
        let error = leaning(&scratch, lean).unwrap_err().to_string();
        assert!(error.contains("tilted"), "{lean}: {error}");
    }
    // Within what rounding explains.
    let scratch = Scratch::new("upright");
    assert!(leaning(&scratch, 0.05).is_ok());
}

#[test]
fn two_series_need_a_choice() {
    let scratch = Scratch::new("two");
    let (a, b) = (scratch.0.join("a"), scratch.0.join("b"));
    write_series(&a, &volume(2), &SeriesInfo::default()).unwrap();
    write_series(&b, &volume(3), &SeriesInfo::default()).unwrap();
    for (k, file) in std::fs::read_dir(&b).unwrap().enumerate() {
        std::fs::copy(file.unwrap().path(), a.join(format!("other{k}.dcm"))).unwrap();
    }
    let error = read_series(&a, None).unwrap_err().to_string();
    assert!(error.contains("2 series"), "{error}");
    let uid = error.rsplit(", ").next().unwrap();
    assert!(read_series(&a, Some(uid)).is_ok());
}

#[test]
fn empty_and_broken_inputs_are_errors() {
    let scratch = Scratch::new("broken");
    assert!(read_series(&scratch.0, None).is_err());
    let path = scratch.0.join("bad.dcm");
    let mut bytes = vec![0u8; 128];
    bytes.extend_from_slice(b"DICMgarbage");
    std::fs::write(&path, bytes).unwrap();
    assert!(read_file(&path).is_err());
    assert!(read_series(&scratch.0, None).is_err());
}

/// A DICOM object without an image, such as a report exported beside a scan.
fn write_without_pixels(path: &std::path::Path, sop_class: &str, series: &str) {
    use dicom_core::{DataElement, PrimitiveValue, VR};
    use dicom_dictionary_std::tags;
    let mut object = dicom_object::InMemDicomObject::new_empty();
    for (tag, value) in [
        (tags::SOP_CLASS_UID, sop_class),
        (tags::SOP_INSTANCE_UID, "2.25.1"),
        (tags::SERIES_INSTANCE_UID, series),
    ] {
        object.put(DataElement::new(tag, VR::UI, PrimitiveValue::from(value)));
    }
    object
        .with_meta(
            dicom_object::FileMetaTableBuilder::new()
                .transfer_syntax("1.2.840.10008.1.2.1")
                .media_storage_sop_class_uid(sop_class)
                .media_storage_sop_instance_uid("2.25.1"),
        )
        .unwrap()
        .write_to_file(path)
        .unwrap();
}

#[test]
fn reports_beside_a_series_are_skipped() {
    let scratch = Scratch::new("report");
    write_series(&scratch.0, &volume(3), &SeriesInfo::default()).unwrap();
    // A structured report, in a series of its own as scanners export it.
    write_without_pixels(
        &scratch.0.join("report.dcm"),
        "1.2.840.10008.5.1.4.1.1.88.11",
        "2.25.2",
    );
    let image = read_series(&scratch.0, None).unwrap();
    assert_eq!(image.geometry().size(), [6, 5, 3]);
}

#[test]
fn an_image_object_without_pixels_is_still_an_error() {
    let scratch = Scratch::new("hollow");
    write_series(&scratch.0, &volume(3), &SeriesInfo::default()).unwrap();
    // CT Image Storage: a damaged slice must not be dropped silently.
    write_without_pixels(
        &scratch.0.join("slice00004.dcm"),
        "1.2.840.10008.5.1.4.1.1.2",
        "2.25.3",
    );
    assert!(read_series(&scratch.0, None).is_err());
}

#[test]
fn an_unreadable_series_does_not_block_the_chosen_one() {
    use dicom_core::{DataElement, PrimitiveValue, VR};
    use dicom_dictionary_std::tags;
    let scratch = Scratch::new("colour");
    write_series(&scratch.0, &volume(3), &SeriesInfo::default()).unwrap();
    let mut colour = dicom_object::open_file(scratch.0.join("slice00001.dcm")).unwrap();
    colour.put(DataElement::new(
        tags::SERIES_INSTANCE_UID,
        VR::UI,
        PrimitiveValue::from("2.25.4"),
    ));
    colour.put(DataElement::new(
        tags::SAMPLES_PER_PIXEL,
        VR::US,
        PrimitiveValue::from(3u16),
    ));
    colour.write_to_file(scratch.0.join("scout.dcm")).unwrap();

    // Without a choice, say what can be chosen rather than fail on the scout.
    let error = read_series(&scratch.0, None).unwrap_err().to_string();
    assert!(error.contains("2 series"), "{error}");
    let uid = error
        .split([' ', ','])
        .find(|w| w.starts_with("2.25.") && *w != "2.25.4")
        .unwrap();
    assert!(read_series(&scratch.0, Some(uid)).is_ok());
    let error = read_series(&scratch.0, Some("2.25.4")).unwrap_err();
    assert!(error.to_string().contains("colour"), "{error}");
}

/// A DICOM file with the given data set, already encoded.
fn raw_file(syntax: &str, body: &[u8]) -> Vec<u8> {
    let mut uid = syntax.as_bytes().to_vec();
    uid.resize(uid.len().next_multiple_of(2), 0);
    let mut bytes = vec![0u8; 128];
    bytes.extend_from_slice(b"DICM\x02\0\0\0UL\x04\0");
    bytes.extend_from_slice(&(uid.len() as u32 + 8).to_le_bytes());
    bytes.extend_from_slice(b"\x02\0\x10\0UI");
    bytes.extend_from_slice(&(uid.len() as u16).to_le_bytes());
    bytes.extend_from_slice(&uid);
    bytes.extend_from_slice(body);
    bytes
}

const EXPLICIT: &str = "1.2.840.10008.1.2.1";

fn refusal(body: &[u8]) -> String {
    // Tests run side by side, so each call needs a directory of its own.
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let serial = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let scratch = Scratch::new(&format!("raw-{serial}"));
    let path = scratch.0.join("raw.dcm");
    std::fs::write(&path, raw_file(EXPLICIT, body)).unwrap();
    read_file(&path).unwrap_err().to_string()
}

#[test]
fn a_value_cannot_claim_more_than_the_file_holds() {
    // A known type, an unrecognised one, and one nested in a sequence item.
    for body in [
        &b"\x08\0\x60\0OB\0\0\xf0\xff\xff\xff"[..],
        &b"\x08\0\x60\0\x7f\0\0\0\x32\x2e\0\xff"[..],
        &b"\x08\0\x40\x11SQ\0\0\xff\xff\xff\xff\xfe\xff\0\xe0\xff\xff\xff\xff\x08\0\x60\0UN\0\0\0\0\0\x40"[..],
    ] {
        let error = refusal(body);
        assert!(error.contains("longer than"), "{error}");
    }
}

#[test]
fn structure_the_parser_would_misread_is_refused() {
    // Three bytes of a two byte number, a delimiter with nothing to end, and
    // compressed fragments under an uncompressed transfer syntax.
    for (body, expected) in [
        (&b"\x28\0\x10\0US\x03\0\x01\0\0"[..], "impossible length"),
        (&b"\xfe\xff\xdd\xe0\x04\0\0\0abcd"[..], "out of place"),
        (
            &b"\xe0\x7f\x10\0OB\0\0\xff\xff\xff\xff"[..],
            "compressed pixel data",
        ),
    ] {
        let error = refusal(body);
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn a_number_cannot_be_declared_a_sequence() {
    // (0028,0106) is US or SS by the pixels. Once they are signed, the parser
    // reads it as numbers whatever the file says, and would fall out of step
    // with a check that walked it as a sequence.
    for body in [
        &b"\x28\0\x03\x01US\x02\0\x01\0\x28\0\x06\x01SQ\0\0\x08\0\0\0\xfe\xff\0\xe0\0\0\0\0"[..],
        &b"\x28\0\x06\x01SQ\0\0\xff\xff\xff\xff\xfe\xff\xdd\xe0\0\0\0\0"[..],
    ] {
        let error = refusal(body);
        assert!(error.contains("declared as a sequence"), "{error}");
    }
}

#[test]
fn a_compressed_file_of_another_series_does_not_block_the_chosen_one() {
    let scratch = Scratch::new("jpeg");
    write_series(&scratch.0, &volume(3), &SeriesInfo::default()).unwrap();
    let jpeg = "1.2.840.10008.1.2.4.50";
    let body = b"\x20\0\x0e\0UI\x06\x002.25.9\xe0\x7f\x10\0OB\0\0\xff\xff\xff\xff";
    std::fs::write(scratch.0.join("scout.dcm"), raw_file(jpeg, body)).unwrap();

    let error = read_series(&scratch.0, None).unwrap_err().to_string();
    assert!(error.contains("2 series"), "{error}");
    let uid = error
        .split([' ', ','])
        .find(|w| w.starts_with("2.25.") && *w != "2.25.9")
        .unwrap();
    assert!(read_series(&scratch.0, Some(uid)).is_ok());
    for error in [
        read_series(&scratch.0, Some("2.25.9")).unwrap_err(),
        read_file(scratch.0.join("scout.dcm")).unwrap_err(),
    ] {
        assert!(matches!(error, itk_core::Error::Unsupported(_)), "{error}");
        assert!(error.to_string().contains("scout.dcm"), "{error}");
    }
}

#[test]
fn nesting_without_end_is_refused() {
    let level = b"\x08\0\x40\x11SQ\0\0\xff\xff\xff\xff\xfe\xff\0\xe0\xff\xff\xff\xff";
    let error = refusal(&level.repeat(100));
    assert!(error.contains("nest too deeply"), "{error}");
}

#[test]
fn sequences_and_every_uncompressed_encoding_are_read() {
    use dicom_core::value::{DataSetSequence, Value};
    use dicom_core::{DataElement, PrimitiveValue, VR};
    use dicom_dictionary_std::tags;
    let scratch = Scratch::new("syntaxes");
    let image = volume(1);
    write_series(&scratch.0, &image, &SeriesInfo::default()).unwrap();
    let source = scratch.0.join("slice00001.dcm");
    for (name, syntax) in [
        ("implicit", "1.2.840.10008.1.2"),
        ("explicit", EXPLICIT),
        ("big", "1.2.840.10008.1.2.2"),
    ] {
        let mut object = dicom_object::open_file(&source).unwrap().into_inner();
        let mut inner = dicom_object::InMemDicomObject::new_empty();
        inner.put(DataElement::new(
            tags::CODE_VALUE,
            VR::SH,
            PrimitiveValue::from("T-D3000"),
        ));
        let mut outer = inner.clone();
        outer.put(DataElement::new(
            tags::PURPOSE_OF_REFERENCE_CODE_SEQUENCE,
            VR::SQ,
            Value::from(DataSetSequence::from(vec![inner])),
        ));
        object.put(DataElement::new(
            tags::ANATOMIC_REGION_SEQUENCE,
            VR::SQ,
            Value::from(DataSetSequence::from(vec![outer.clone(), outer])),
        ));
        let path = scratch.0.join(name);
        object
            .with_meta(
                dicom_object::FileMetaTableBuilder::new()
                    .transfer_syntax(syntax)
                    .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.7")
                    .media_storage_sop_instance_uid("2.25.5"),
            )
            .unwrap()
            .write_to_file(&path)
            .unwrap();
        let AnyImage::I16(back) = read_file(&path).unwrap() else {
            panic!("{name}: expected i16");
        };
        assert_eq!(back.data(), image.data(), "{name}");
    }
}

#[test]
fn damaged_files_do_not_panic() {
    let scratch = Scratch::new("damage");
    write_series(&scratch.0, &volume(1), &SeriesInfo::default()).unwrap();
    let path = scratch.0.join("slice00001.dcm");
    let original = std::fs::read(&path).unwrap();
    // A linear congruential sequence: the same damage on every run.
    let mut state = 1u64;
    let mut below = |n: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 33) as usize % n.max(1)
    };
    for round in 0..3000 {
        let mut bytes = original.clone();
        for _ in 0..=below(3) {
            // Past the preamble, which is not parsed.
            let at = 128 + below(bytes.len().saturating_sub(128));
            if at >= bytes.len() {
                break;
            }
            match below(4) {
                0 => bytes[at] = below(256) as u8,
                1 => bytes.truncate(at),
                2 => bytes
                    .iter_mut()
                    .skip(at)
                    .take(4)
                    .for_each(|b| *b = [0, 0xff, 0x7f][below(3)]),
                _ => {
                    bytes.drain(at..at + below(bytes.len() - at));
                }
            }
        }
        std::fs::write(&path, bytes).unwrap();
        let outcome = std::panic::catch_unwind(|| read_file(&path).is_ok());
        assert!(outcome.is_ok(), "panic in round {round}");
    }
}

/// A 2x2 image of three frames, values 0 to 11, plus the given attributes.
fn frames(
    scratch: &Scratch,
    extra: impl IntoIterator<Item = (dicom_core::Tag, dicom_core::VR, dicom_core::PrimitiveValue)>,
) -> itk_core::Result<AnyImage> {
    use dicom_core::{DataElement, PrimitiveValue, VR};
    use dicom_dictionary_std::tags;
    let mut object = dicom_object::InMemDicomObject::new_empty();
    let numbers = [
        (tags::SAMPLES_PER_PIXEL, 1u16),
        (tags::ROWS, 2),
        (tags::COLUMNS, 2),
        (tags::BITS_ALLOCATED, 16),
        (tags::BITS_STORED, 16),
        (tags::PIXEL_REPRESENTATION, 0),
    ];
    for (tag, value) in numbers {
        object.put(DataElement::new(tag, VR::US, PrimitiveValue::from(value)));
    }
    let text = [
        (tags::NUMBER_OF_FRAMES, VR::IS, "3"),
        (tags::IMAGE_POSITION_PATIENT, VR::DS, "1\\2\\3"),
        (tags::IMAGE_ORIENTATION_PATIENT, VR::DS, "1\\0\\0\\0\\1\\0"),
    ];
    for (tag, vr, value) in text {
        object.put(DataElement::new(tag, vr, PrimitiveValue::from(value)));
    }
    let words: Vec<u16> = (0..12).collect();
    object.put(DataElement::new(
        tags::PIXEL_DATA,
        VR::OW,
        PrimitiveValue::U16(words.into()),
    ));
    for (tag, vr, value) in extra {
        object.put(DataElement::new(tag, vr, value));
    }
    let path = scratch.0.join("frames.dcm");
    object
        .with_meta(
            dicom_object::FileMetaTableBuilder::new()
                .transfer_syntax("1.2.840.10008.1.2.1")
                .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.7")
                .media_storage_sop_instance_uid("2.25.2"),
        )
        .unwrap()
        .write_to_file(&path)
        .unwrap();
    read_file(&path)
}

fn decimal(
    tag: dicom_core::Tag,
    value: &str,
) -> (dicom_core::Tag, dicom_core::VR, dicom_core::PrimitiveValue) {
    (tag, dicom_core::VR::DS, value.into())
}

#[test]
fn a_rounded_orientation_is_made_exact() {
    use dicom_dictionary_std::tags;
    let scratch = Scratch::new("rounded");
    let image = frames(
        &scratch,
        [decimal(
            tags::IMAGE_ORIENTATION_PATIENT,
            "-0.6874\\0.0522\\-0.7244\\-0.7259\\-0.0184\\0.6876",
        )],
    )
    .unwrap();
    let d = image.geometry().direction();
    for a in 0..3 {
        for b in 0..3 {
            let dot: f64 = (0..3).map(|r| d[r * 3 + a] * d[r * 3 + b]).sum();
            let expected = f64::from(u8::from(a == b));
            assert!((dot - expected).abs() < 1e-12, "{a} {b} {dot}");
        }
    }
}

#[test]
fn a_series_cannot_be_written_from_sheared_axes() {
    let scratch = Scratch::new("shear");
    let geometry = itk_core::Geometry::new(&[2, 2, 2])
        .unwrap()
        .with_direction(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.3, 0.0, 0.0, 1.0])
        .unwrap();
    let image = itk_core::Image::filled(geometry, 0i16).unwrap();
    let error = write_series(&scratch.0, &image, &SeriesInfo::default()).unwrap_err();
    assert!(error.to_string().contains("perpendicular"), "{error}");
}

#[test]
fn orientation_must_be_two_perpendicular_unit_vectors() {
    use dicom_dictionary_std::tags;
    let scratch = Scratch::new("cosines");
    let turned = |value| frames(&scratch, [decimal(tags::IMAGE_ORIENTATION_PATIENT, value)]);
    // Rounded to a few places is still an orientation.
    assert!(turned("0.707\\0.707\\0\\-0.707\\0.707\\0").is_ok());
    assert!(turned("0.577\\0.577\\0.577\\-0.707\\0.707\\0").is_ok());
    for value in [
        "1\\0\\8\\0\\1\\0",
        "2\\0\\0\\0\\1\\0",
        "1\\0\\0\\0.6\\0.8\\0",
        "0\\0\\0\\0\\0\\0",
    ] {
        let error = turned(value).unwrap_err().to_string();
        assert!(error.contains("ImageOrientationPatient"), "{error}");
    }
}

#[test]
fn a_negative_frame_spacing_runs_against_the_slice_normal() {
    use dicom_dictionary_std::tags;
    let scratch = Scratch::new("backwards");
    let image = frames(&scratch, [decimal(tags::SPACING_BETWEEN_SLICES, "-4")]).unwrap();
    assert_eq!(image.geometry().spacing()[2], 4.0);
    assert_eq!(image.geometry().direction_at(2, 2), -1.0);
    assert_eq!(image.geometry().origin(), [1.0, 2.0, 3.0]);
}

#[test]
fn a_dose_grid_takes_its_step_from_the_frame_offsets_and_is_scaled() {
    use dicom_dictionary_std::tags;
    let scratch = Scratch::new("dose");
    let scaling = || decimal(tags::DOSE_GRID_SCALING, "0.5");
    // Offsets relative to the first frame, or the patient z of each.
    for (offsets, direction) in [("0\\5\\10", 1.0), ("0\\-5\\-10", -1.0), ("3\\8\\13", 1.0)] {
        let given = decimal(tags::GRID_FRAME_OFFSET_VECTOR, offsets);
        let image = frames(&scratch, [given, scaling()]).unwrap();
        assert_eq!(image.geometry().spacing()[2], 5.0, "{offsets}");
        assert_eq!(image.geometry().direction_at(2, 2), direction, "{offsets}");
        assert_eq!(image.cast::<f32>().data()[11], 5.5, "{offsets}");
    }
    for offsets in ["0\\5\\20", "0\\0\\0", "0\\5", "7\\12\\17"] {
        let given = decimal(tags::GRID_FRAME_OFFSET_VECTOR, offsets);
        assert!(frames(&scratch, [given]).is_err(), "{offsets}");
    }
}

#[test]
fn a_volume_takes_its_place_from_its_detector() {
    use dicom_core::value::DataSetSequence;
    use dicom_core::{DataElement, VR};
    use dicom_dictionary_std::tags;
    let scratch = Scratch::new("detector");
    let mut detector = dicom_object::InMemDicomObject::new_empty();
    for (tag, value) in [
        (tags::IMAGE_POSITION_PATIENT, "7\\8\\9"),
        (tags::IMAGE_ORIENTATION_PATIENT, "1\\0\\0\\0\\0\\-1"),
    ] {
        detector.put(DataElement::new(tag, VR::DS, value));
    }
    // A top-level position would win, so this object has none.
    let path = scratch.0.join("frames.dcm");
    frames(&scratch, []).unwrap();
    let mut object = dicom_object::open_file(&path).unwrap();
    object.remove_element(tags::IMAGE_POSITION_PATIENT);
    object.remove_element(tags::IMAGE_ORIENTATION_PATIENT);
    object.put(DataElement::new(
        tags::DETECTOR_INFORMATION_SEQUENCE,
        VR::SQ,
        DataSetSequence::from(vec![detector]),
    ));
    object.write_to_file(&path).unwrap();
    let image = read_file(&path).unwrap();
    assert_eq!(image.geometry().origin(), [7.0, 8.0, 9.0]);
    assert_eq!(image.geometry().direction_at(2, 1), -1.0);
}

#[test]
fn an_empty_slice_thickness_is_the_same_as_none() {
    use dicom_dictionary_std::tags;
    let scratch = Scratch::new("empty");
    let image = frames(&scratch, [decimal(tags::SLICE_THICKNESS, "")]).unwrap();
    assert_eq!(image.geometry().spacing()[2], 1.0);
    // An empty position is not the origin.
    assert!(frames(&scratch, [decimal(tags::IMAGE_POSITION_PATIENT, "")]).is_err());
}

#[test]
fn values_that_cannot_be_decoded_exactly_are_refused() {
    use dicom_core::{PrimitiveValue, VR};
    use dicom_dictionary_std::tags;
    let scratch = Scratch::new("inexact");
    let high_bit = |bit: u16| (tags::HIGH_BIT, VR::US, PrimitiveValue::from(bit));
    assert!(frames(&scratch, [high_bit(15)]).is_ok());
    assert!(frames(&scratch, [high_bit(11)]).is_err());
    let table = (
        tags::MODALITY_LUT_SEQUENCE,
        VR::LO,
        PrimitiveValue::from("table"),
    );
    assert!(frames(&scratch, [table]).is_err());
}
