# Patient data

Medical image files can hold protected health information: DICOM attributes
such as names and identifiers, NRRD and MetaImage header fields, file names,
and the anatomy itself (a head scan can reveal a face).

- The crates make no network connections and write only the files you name.
- Converting from DICOM keeps pixels and geometry and drops DICOM attributes.
  That is **not** de-identification: pixels can contain burned-in text, and a
  face can be reconstructed from a volume.
- Error messages can include file paths and DICOM series UIDs. Treat logs
  accordingly.
- Never put real patient data in an issue, test, or example. `itk fake` makes
  synthetic data.
