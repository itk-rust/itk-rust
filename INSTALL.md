# Install

| channel | status |
| ------- | ------ |
| Cargo | 0.1.1 |
| Homebrew | 0.1.1 |
| Chocolatey, Winget | 0.1.0 submitted, waiting for their reviewers |
| Scoop, APT | not yet available |

## The command

```sh
cargo install itk                      # any platform with Rust 1.99 or later
brew install itk-rust/tap/itk          # macOS and Linux
sudo apt install itk                   # Debian and Ubuntu: not yet available
```

```powershell
choco install itk                      # Windows
winget install itk-rust.itk            # Windows
scoop bucket add itk-rust https://github.com/itk-rust/scoop-bucket   # not yet available
scoop install itk-rust/itk             # Windows
```

Each installs one self-contained executable, `itk`.

### Homebrew and the other `itk`

Homebrew's own repository already has a formula named `itk`: the C++ Insight
Toolkit. So `brew install itk` installs **that**, not this project. Use the full
name `itk-rust/tap/itk`. The two formulae share a name, so Homebrew will not
keep both installed at once; use `cargo install itk` if you need both.

### APT (Debian and Ubuntu, amd64 and arm64)

Not yet available: the repository is not online. Once it is, `apt install itk`
will work after you add the project's signed repository. The package is not part
of Debian or Ubuntu themselves.

```sh
sudo install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://itk-rust.github.io/apt/itk.asc | sudo tee /etc/apt/keyrings/itk.asc >/dev/null
sudo tee /etc/apt/sources.list.d/itk.sources >/dev/null <<'SOURCES'
Types: deb
URIs: https://itk-rust.github.io/apt
Suites: ./
Signed-By: /etc/apt/keyrings/itk.asc
SOURCES
sudo apt update
sudo apt install itk
```

### Windows

`choco install itk` and `winget install itk-rust.itk` work once Chocolatey's and
Microsoft's reviewers accept the packages. Scoop
uses the project's own bucket. Each release also carries `.zip` archives for
x64 and Arm.

## As a library

```sh
cargo add itk --no-default-features --features io,filter
```

| feature | gives | default |
| ------- | ----- | ------- |
| `io` | `itk::io` | via `cli` |
| `dicom` | `itk::dicom`, DICOM in `itk::io` | via `cli` |
| `filter` | `itk::filter` | via `cli` |
| `segmentation` | `itk::segmentation` | via `cli` |
| `registration` | `itk::registration` | via `cli` |
| `fake` | `itk::fake` | via `cli` |
| `full` | all of the above | via `cli` |
| `cli` | `itk::cli` and the `itk` binary | **on** |

`cli` is on by default so `cargo install itk` works. Libraries should turn
default features off. `itk::Image` and the other core types are always there.

## From source

```sh
git clone https://github.com/itk-rust/itk-rust.git
cd itk-rust
cargo test
cargo install --path itk --locked
```

Rust 1.99 or later; `rust-toolchain.toml` pins 1.101.0 for rustup users.
No C or C++ compiler, CMake, or ITK installation is needed.

## Verify

```sh
itk --version
itk fake sphere sphere.nrrd && itk info sphere.nrrd
```

## Uninstall

```sh
cargo uninstall itk    # or: brew uninstall itk, sudo apt remove itk,
                       #     choco uninstall itk, scoop uninstall itk
```
