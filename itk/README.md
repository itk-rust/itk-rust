# itk

The umbrella crate of ITK for Rust, and the `itk` command.

```sh
cargo install itk                 # the command
cargo add itk --no-default-features --features io,filter   # the library
```

```rust,no_run
use itk::{filter, io};

let image = io::read("head.nii.gz")?.cast::<i16>();
let smooth = filter::gaussian(&image, 1.0)?;
io::write("smooth.nrrd", &smooth.into())?;
# Ok::<(), itk::Error>(())
```

Features: `io`, `dicom`, `filter`, `segmentation`, `registration`, `fake`,
`full` (all of those), and `cli` (default: `full` plus the command).

Part of the [itk-rust](https://github.com/itk-rust/itk-rust) workspace. Documentation:
<https://itk-rust.github.io/>.

## Credit

Inspired by the [Insight Toolkit (ITK)](https://itk.org), whose concepts and
names it follows. ITK is copyright NumFOCUS and the Insight Software
Consortium. This is an independent project, not affiliated with or endorsed by
them. See [NOTICE](NOTICE).

Not a medical device. Not for diagnosis or treatment.

## License

[Apache-2.0](LICENSE), the same license as ITK.
