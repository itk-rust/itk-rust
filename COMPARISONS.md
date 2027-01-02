# Comparisons

**Use [ITK](https://itk.org)** (C++, or `pip install itk`) if you need its
breadth: level sets, demons, vector images and meshes, compressed and colour
DICOM, many more formats, wider multithreading, GPU support, and twenty years of
validation. This project covers only [part of that](spec/coverage.md).

**Use [SimpleITK](https://simpleitk.org)** for a simpler interface to ITK.

**Use this project** when you want a small, memory-safe, dependency-light Rust
library or a single static command for common tasks, with no C++ toolchain.

**Use [dicom-rs](https://github.com/Enet4/dicom-rs)** for general DICOM work;
`itk-dicom` is built on it.

Known limits of 0.2.0: scalar pixels only; 1 to 4 dimensions; no compressed or
enhanced multi-frame DICOM; no demons or level sets; no meshes; no TIFF, JPEG,
HDF5, or MINC; no NIfTI-2.
