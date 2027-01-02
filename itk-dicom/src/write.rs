use std::path::Path;

use dicom_core::{DataElement, PrimitiveValue, Tag, VR};
use dicom_dictionary_std::{tags, uids};
use dicom_object::{FileMetaTableBuilder, InMemDicomObject};
use itk_core::{Error, Image, Result};

/// Descriptive values for a written series.
#[derive(Clone, Debug)]
pub struct SeriesInfo {
    /// `PatientName`. Do not put a real name in test data.
    pub patient_name: String,
    /// `PatientID`.
    pub patient_id: String,
    /// `Modality`, such as `CT`.
    pub modality: String,
    /// `SeriesDescription`.
    pub description: String,
}

impl Default for SeriesInfo {
    fn default() -> Self {
        Self {
            patient_name: "FAKE^PHANTOM".into(),
            patient_id: "FAKE-0000".into(),
            modality: "OT".into(),
            description: "Synthetic data from ITK for Rust".into(),
        }
    }
}

/// FNV-1a, to derive UIDs from content: equal input gives an equal UID.
fn hash(mut state: u128, bytes: &[u8]) -> u128 {
    for &b in bytes {
        state = (state ^ u128::from(b)).wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013B);
    }
    state
}

fn uid(seed: u128, label: &str) -> String {
    // The UUID-derived root of DICOM PS3.5 B.2.
    format!("2.25.{}", hash(seed, label.as_bytes()))
}

/// Writes a 3D image as one Secondary Capture file per slice into a directory,
/// which is created if missing. Existing files of the same names are replaced.
///
/// # Errors
///
/// If the image is not 3D, is too large for DICOM, has axes that are not
/// perpendicular unit vectors, or cannot be written.
pub fn write_series(
    directory: impl AsRef<Path>,
    image: &Image<i16>,
    info: &SeriesInfo,
) -> Result<()> {
    let geometry = image.geometry();
    let &[columns, rows, slices] = geometry.size() else {
        return Err(Error::unsupported(
            "DICOM series are written from 3D images",
        ));
    };
    // A slice says nothing of shear, and the reader refuses a tilted stack.
    let perpendicular = (0..3).all(|a| {
        (0..3).all(|b| {
            let dot: f64 = (0..3)
                .map(|r| geometry.direction_at(r, a) * geometry.direction_at(r, b))
                .sum();
            (dot - f64::from(u8::from(a == b))).abs() <= 1e-3
        })
    });
    if !perpendicular {
        return Err(Error::unsupported(
            "DICOM series are written from images whose axes are perpendicular unit vectors",
        ));
    }
    let side =
        |v: usize| u16::try_from(v).map_err(|_| Error::unsupported("DICOM slice is too large"));
    let (columns16, rows16) = (side(columns)?, side(rows)?);

    let mut seed = hash(
        0x6C62_272E_07BB_0142_62B8_2175_6295_C58D,
        format!("{geometry:?}{info:?}").as_bytes(),
    );
    for &v in image.data() {
        seed = hash(seed, &v.to_le_bytes());
    }
    let study = uid(seed, "study");
    let series = uid(seed, "series");
    let frame_of_reference = uid(seed, "frame");

    std::fs::create_dir_all(directory.as_ref())?;
    for k in 0..slices {
        let instance = uid(seed, &format!("instance{k}"));
        let point = geometry.index_to_point(&[0.0, 0.0, k as f64]);
        let list = |values: &[f64]| {
            let v: Vec<String> = values.iter().map(|v| format!("{v:.6}")).collect();
            v.join("\\")
        };
        let orientation = [
            geometry.direction_at(0, 0),
            geometry.direction_at(1, 0),
            geometry.direction_at(2, 0),
            geometry.direction_at(0, 1),
            geometry.direction_at(1, 1),
            geometry.direction_at(2, 1),
        ];
        let spacing = geometry.spacing();

        let mut object = InMemDicomObject::new_empty();
        let mut put = |tag: Tag, vr: VR, value: PrimitiveValue| {
            object.put(DataElement::new(tag, vr, value));
        };
        let text = |s: &str| PrimitiveValue::from(s.to_string());
        put(
            tags::SOP_CLASS_UID,
            VR::UI,
            text(uids::SECONDARY_CAPTURE_IMAGE_STORAGE),
        );
        put(tags::SOP_INSTANCE_UID, VR::UI, text(&instance));
        put(tags::STUDY_INSTANCE_UID, VR::UI, text(&study));
        put(tags::SERIES_INSTANCE_UID, VR::UI, text(&series));
        put(
            tags::FRAME_OF_REFERENCE_UID,
            VR::UI,
            text(&frame_of_reference),
        );
        put(tags::PATIENT_NAME, VR::PN, text(&info.patient_name));
        put(tags::PATIENT_ID, VR::LO, text(&info.patient_id));
        put(tags::MODALITY, VR::CS, text(&info.modality));
        put(tags::SERIES_DESCRIPTION, VR::LO, text(&info.description));
        put(tags::CONVERSION_TYPE, VR::CS, text("SYN"));
        put(tags::INSTANCE_NUMBER, VR::IS, text(&(k + 1).to_string()));
        put(
            tags::IMAGE_POSITION_PATIENT,
            VR::DS,
            text(&list(&point[..3])),
        );
        put(
            tags::IMAGE_ORIENTATION_PATIENT,
            VR::DS,
            text(&list(&orientation)),
        );
        put(
            tags::PIXEL_SPACING,
            VR::DS,
            text(&list(&[spacing[1], spacing[0]])),
        );
        put(
            tags::SPACING_BETWEEN_SLICES,
            VR::DS,
            text(&list(&[spacing[2]])),
        );
        put(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1u16));
        put(
            tags::PHOTOMETRIC_INTERPRETATION,
            VR::CS,
            text("MONOCHROME2"),
        );
        put(tags::ROWS, VR::US, PrimitiveValue::from(rows16));
        put(tags::COLUMNS, VR::US, PrimitiveValue::from(columns16));
        put(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(16u16));
        put(tags::BITS_STORED, VR::US, PrimitiveValue::from(16u16));
        put(tags::HIGH_BIT, VR::US, PrimitiveValue::from(15u16));
        put(
            tags::PIXEL_REPRESENTATION,
            VR::US,
            PrimitiveValue::from(1u16),
        );
        let slice = &image.data()[k * columns * rows..(k + 1) * columns * rows];
        let words: Vec<u16> = slice.iter().map(|&v| v.cast_unsigned()).collect();
        put(tags::PIXEL_DATA, VR::OW, PrimitiveValue::U16(words.into()));

        let file = object
            .with_meta(
                FileMetaTableBuilder::new()
                    .transfer_syntax(uids::EXPLICIT_VR_LITTLE_ENDIAN)
                    .media_storage_sop_class_uid(uids::SECONDARY_CAPTURE_IMAGE_STORAGE)
                    .media_storage_sop_instance_uid(instance.as_str()),
            )
            .map_err(|e| Error::format(e.to_string()))?;
        file.write_to_file(directory.as_ref().join(format!("slice{:05}.dcm", k + 1)))
            .map_err(|e| Error::format(e.to_string()))?;
    }
    Ok(())
}
