//! The runner that `interop/threshold.py` compares with ITK.
//!
//! `run_threshold OPERATION OUTPUT INPUT... [--key value]...`
//!
//! - `histogram-threshold OUTPUT INPUT --method NAME [--bins N] [--auto BOOL]`
//!   writes the mask and prints the threshold.
//! - `calculate OUTPUT --method NAME --counts "1,2;3,4" --lower A --upper B`
//!   prints a threshold, or `error`, for each histogram. Nothing is written.

use std::collections::HashMap;
use std::path::Path;
use std::process::ExitCode;

use itk::segmentation::{
    Histogram, HistogramThresholdOptions, ThresholdMethod, histogram_threshold,
};
use itk::{AnyImage, Error, Result, with_image};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("run_threshold: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<()> {
    let mut words = Vec::new();
    let mut options = HashMap::new();
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        match arg.strip_prefix("--") {
            Some(key) => {
                let value = rest
                    .next()
                    .ok_or_else(|| Error::invalid(format!("--{key} needs a value")))?;
                options.insert(key, value.as_str());
            }
            None => words.push(arg.as_str()),
        }
    }
    let option = |key: &str| {
        options
            .get(key)
            .copied()
            .ok_or_else(|| Error::invalid(format!("--{key} is required")))
    };
    let name = option("method")?;
    let method = ThresholdMethod::ALL
        .into_iter()
        .find(|m| m.name() == name)
        .ok_or_else(|| Error::invalid(format!("unknown method {name:?}")))?;
    match words[..] {
        ["calculate", _] => {
            let number = |key: &str| {
                option(key)?
                    .parse::<f64>()
                    .map_err(|_| Error::invalid(format!("--{key} is not a number")))
            };
            let (lower, upper) = (number("lower")?, number("upper")?);
            for counts in option("counts")?.split(';') {
                let counts = counts
                    .split(',')
                    .map(|c| c.parse::<u64>().map_err(|_| Error::invalid("count")))
                    .collect::<Result<Vec<_>>>()?;
                let histogram = Histogram::new(counts, lower, upper)?;
                match method.threshold(&histogram) {
                    Ok(threshold) => println!("{threshold}"),
                    Err(_) => println!("error"),
                }
            }
            Ok(())
        }
        ["histogram-threshold", output, input] => {
            let mut settings = HistogramThresholdOptions::default();
            if let Some(bins) = options.get("bins") {
                settings.bins = bins.parse().map_err(|_| Error::invalid("--bins"))?;
            }
            if let Some(auto) = options.get("auto") {
                let auto = auto.parse().map_err(|_| Error::invalid("--auto"))?;
                settings.auto_minimum_maximum = Some(auto);
            }
            let image = itk::io::read(Path::new(input))?;
            let (mask, threshold) =
                with_image!(image, i => histogram_threshold(&i, method, &settings))?;
            itk::io::write(Path::new(output), &AnyImage::from(mask))?;
            println!("{threshold}");
            Ok(())
        }
        _ => Err(Error::invalid("unknown operation or wrong number of paths")),
    }
}
