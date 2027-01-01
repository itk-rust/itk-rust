//! The `itk` command line: inspect, convert, filter, segment, register, and
//! fake medical images.
//!
//! [`run`] reads the process arguments; [`run_from`] takes them from the caller.

mod args;
mod commands;

use std::ffi::OsString;
use std::io::Write;
use std::process::ExitCode;

use clap::Parser;
use itk_core::Result;

/// Runs the command with the process's arguments and standard output.
pub fn run() -> ExitCode {
    let cli = args::Cli::parse();
    let mut out = std::io::stdout().lock();
    match commands::execute(cli, &mut out).and_then(|()| Ok(out.flush()?)) {
        Ok(()) => ExitCode::SUCCESS,
        // A reader such as `head` closed the pipe: not a failure.
        Err(itk_core::Error::Io(e)) if e.kind() == std::io::ErrorKind::BrokenPipe => {
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("itk: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Runs the command with the given arguments, the first being the program
/// name, writing text output to `out`.
///
/// # Errors
///
/// If the arguments are unusable (including `--help`) or the command fails.
pub fn run_from<I, T>(arguments: I, out: &mut impl Write) -> Result<()>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = args::Cli::try_parse_from(arguments)
        .map_err(|e| itk_core::Error::invalid(e.to_string()))?;
    commands::execute(cli, out)
}
