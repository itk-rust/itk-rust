//! Runs one `itk::io` operation, for the comparison with ITK in
//! `interop/formats.py`.
//!
//! `run_formats OPERATION OUTPUT INPUT... [--key value]...`

use std::collections::HashMap;
use std::process::ExitCode;

use itk::io::formats::{series, transforms};
use itk::io::{WriteOptions, read, write, write_with};
use itk::{Error, Result};

fn run(
    operation: &str,
    output: &str,
    inputs: &[String],
    options: &HashMap<String, String>,
) -> Result<()> {
    let input = || {
        inputs
            .first()
            .ok_or_else(|| Error::invalid("an input is needed"))
    };
    let option = |name: &str| {
        options
            .get(name)
            .ok_or_else(|| Error::invalid(format!("--{name} is needed")))
    };
    match operation {
        // Reads a file of any format.
        "convert" => write(output, &read(input()?)?),
        // Writes the input to `--to`, and what that reads back as to the output.
        "write" => {
            let to = option("to")?;
            let compress = options.get("compress").is_some_and(|v| v == "true");
            write_with(to, &read(input()?)?, WriteOptions { compress })?;
            write(output, &read(to)?)
        }
        // Reads the inputs as the slices of one image.
        "series-read" => write(output, &series::read(inputs)?),
        // Writes the input as files named by `--format`, numbered from zero,
        // and what those read back as to the output.
        "series-write" => {
            let image = read(input()?)?;
            let n = image.geometry().ndim();
            let count = image.geometry().size()[n - 1] as u64;
            let files = series::numeric_file_names(option("format")?, 0, count - 1, 1)?;
            series::write(&files, &image, WriteOptions::default())?;
            write(output, &series::read(&files)?)
        }
        "series-names" => {
            let number = |name: &str| {
                option(name)?
                    .parse()
                    .map_err(|_| Error::invalid(format!("--{name} is not a number")))
            };
            for name in series::numeric_file_names(
                option("format")?,
                number("start")?,
                number("end")?,
                number("increment")?,
            )? {
                println!("{name}");
            }
            Ok(())
        }
        // Prints the transform of a file as `n`, the matrix, and the offset;
        // writes the records to `--to` if given.
        "transform" => {
            let records = transforms::read(input()?)?;
            if let Some(to) = options.get("to") {
                transforms::write(to, &records)?;
            }
            if options.get("copy").is_some_and(|v| v == "true") {
                return Ok(());
            }
            let affine = transforms::to_affine(&records)?;
            let n = affine.ndim;
            let values = (0..n)
                .flat_map(|r| affine.matrix[r][..n].to_vec())
                .chain(affine.offset[..n].iter().copied())
                .map(|v| v.to_string())
                .collect::<Vec<_>>();
            println!("{n} {}", values.join(" "));
            Ok(())
        }
        other => Err(Error::invalid(format!("unknown operation {other}"))),
    }
}

fn main() -> ExitCode {
    let mut arguments = std::env::args().skip(1);
    let mut positional = Vec::new();
    let mut options = HashMap::new();
    while let Some(argument) = arguments.next() {
        match argument.strip_prefix("--") {
            Some(key) => {
                options.insert(key.to_string(), arguments.next().unwrap_or_default());
            }
            None => positional.push(argument),
        }
    }
    let [operation, output, inputs @ ..] = positional.as_slice() else {
        eprintln!("usage: run_formats OPERATION OUTPUT INPUT... [--key value]...");
        return ExitCode::FAILURE;
    };
    match run(operation, output, inputs, &options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
