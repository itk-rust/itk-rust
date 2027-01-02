# Releasing

## Order

1. Set the version in the root `Cargo.toml` (`[workspace.package]` and each
   internal dependency), update `CHANGELOG.md` and `CITATION.cff`. On the
   website, update the help text on the command line page
   (`src/routes/docs/cli/+page.svelte`) and the version on the install page.
2. Publish the crates. This cannot be undone:
   `cargo publish --workspace --dry-run`, then `cargo publish --workspace`.
   That makes `cargo install itk` work.
3. Push a `v<version>` tag. `.github/workflows/release.yml` (cargo-dist) builds
   six targets and creates the GitHub Release with archives, checksums, shell and
   PowerShell installers, and the Homebrew formula `itk.rb`. Then
   `packages.yml` adds `itk.json` (Scoop), `itk.<version>.nupkg` (Chocolatey),
   and `.deb` files.

The downloads in every package need the release to be **public**.

## Publish to each channel

| channel | one-time setup | each release |
| ------- | -------------- | ------------ |
| Homebrew | create `itk-rust/homebrew-tap` | copy `itk.rb` to `Formula/` |
| Scoop | create `itk-rust/scoop-bucket` | copy `itk.json` to `bucket/` |
| Chocolatey | chocolatey.org account and API key | `choco push` the `.nupkg`; wait for moderation |
| Winget | a fork of `microsoft/winget-pkgs`, and their CLA | run `bin/winget-manifest`, open a pull request |
| APT | create `itk-rust/apt` with GitHub Pages, and a GPG signing key | `bin/apt-repository debs/ apt/ <key>`, commit, push |

## Scripts

- `bin/scoop-manifest DIR OUTFILE`
- `bin/choco-package DIR OUTDIR`
- `bin/winget-manifest DIR OUTDIR`
- `bin/deb-package DIR OUTDIR` (needs `dpkg-deb`)
- `bin/apt-repository DEBDIR REPODIR GPG_KEY_ID`

`release.yml` is generated: change `dist-workspace.toml`, then `dist generate`.
