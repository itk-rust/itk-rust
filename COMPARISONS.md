# Comparisons

**Use [ITK](https://itk.org)** (C++, or `pip install itk`) if you need its
breadth: hundreds of filters, level sets, deformable registration, compressed
and colour DICOM, many more formats, multithreading, GPU support, and twenty
years of validation. This project covers a small part of that.

**Use [SimpleITK](https://simpleitk.org)** for a simpler interface to ITK.

**Use this project** when you want a small, memory-safe, dependency-light Rust
library or a single static command for common tasks, with no C++ toolchain.

**Use [dicom-rs](https://github.com/Enet4/dicom-rs)** for general DICOM work;
`itk-dicom` is built on it.

Known limits of 0.1.1: scalar pixels only; 1 to 4 dimensions; only the median
filter and binary morphology use more than one processor;
no compressed or enhanced multi-frame DICOM; no deformable registration; no
`.hdr/.img` NIfTI pairs or NIfTI-2.
