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

/// Parses the arguments, the first being the program name.
fn parse<I, T>(arguments: I) -> std::result::Result<args::Cli, clap::Error>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let mut words: Vec<OsString> = arguments.into_iter().map(Into::into).collect();
    // A command with nothing after it asks what it offers.
    if words.len() == 2 && ["fake", "filter", "segment"].iter().any(|&c| words[1] == c) {
        words.push("--help".into());
    }
    args::Cli::try_parse_from(words)
}

/// Runs the command with the process's arguments and standard output.
pub fn run() -> ExitCode {
    // Prints help or a usage error and exits, with clap's exit codes.
    let cli = parse(std::env::args_os()).unwrap_or_else(|e| e.exit());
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
/// If the arguments are unusable (including `--help`, and `fake` alone, which
/// means `fake --help`, and likewise `filter` and `segment`) or the command
/// fails.
pub fn run_from<I, T>(arguments: I, out: &mut impl Write) -> Result<()>
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = parse(arguments).map_err(|e| itk_core::Error::invalid(e.to_string()))?;
    commands::execute(cli, out)
}
