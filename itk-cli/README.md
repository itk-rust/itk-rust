# itk-cli

The command line of ITK for Rust, as a library and the `itk-cli` binary. Most
users want `cargo install itk`, which installs the same command as `itk`.

```sh
itk fake head-ct head.nii.gz --labels truth.nrrd
itk info head.nii.gz --stats
itk filter threshold head.nii.gz bone.mha --lower 500
itk segment connected bone.mha parts.nrrd --min-size 10
itk register fixed.nrrd moving.nrrd -o aligned.nrrd --transform-out t.tfm
```

Run `itk help` for every command.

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
