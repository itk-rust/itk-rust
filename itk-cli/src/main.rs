//! The `itk-cli` binary. The same command is installed as `itk` by the `itk` crate.

#![forbid(unsafe_code)]

fn main() -> std::process::ExitCode {
    itk_cli::run()
}
