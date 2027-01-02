# AGENTS.md

## Specification first

[`spec/`](spec/index.md) is the source of truth. Read it before changing
behaviour. Where code and spec disagree, fix the code, or change the spec on
purpose in the same change.

## Layout

One directory per crate, plus `itk-rust.github.io/` (website), `packaging/`,
`bin/` (release scripts), and `interop/` (comparisons with ITK). One
`Cargo.lock` at the root. Remaining work is in `tasks.md`.

```
itk-core
  +-- itk-io ------ itk-dicom
  +-- itk-filter -- itk-segmentation, itk-registration
  +-- itk-fake
itk-cli    uses all of the above
itk        re-exports all of the above; owns the `itk` binary
```

## Downstream

The `mri-rust` workspace depends on `itk`, at an exact version, with
`default-features = false`. Keep that build pure Rust and free of third-party
dependencies, and treat changes to `Image` and `Geometry` as breaking.
`itk/tests/core_only.rs` guards the calls it makes.
## Check

```sh
cargo fmt --all --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test
RUSTDOCFLAGS='-D warnings' cargo doc --no-deps --all-features
cargo deny --all-features check
```

After changing behaviour, also run `interop/run.sh`, and add a comparison for
anything ported from ITK. `interop/coverage.py` regenerates `spec/coverage.md`.

## Rules

- No `unsafe`. No `unwrap`, `expect`, or `panic` outside tests.
- File input is hostile: check sizes before allocating, never read past what a
  header declares, keep detached data files inside the header's directory.
- Wrong geometry is worse than an error. Refuse what cannot be read exactly.
- Keep `itk` free of logic; it only re-exports.
- Follow ITK's names and conventions. Where behaviour differs, say so in the
  item's documentation.
- Do not copy ITK source. Keep credit to ITK in `NOTICE`, `README.md`, the
  CLI help, and the website.
- Never commit real patient data. Use `itk-fake`.
- Each crate carries copies of the root `LICENSE` and `NOTICE`.
