//! Tests of `itk-cli`.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "a test fails by panicking"
)]

use std::path::PathBuf;

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("itk-cli-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn run(&self, line: &str) -> Result<String, itk_core::Error> {
        let mut out = Vec::new();
        let words = line.split_whitespace().map(|w| {
            w.strip_prefix('@')
                .map_or_else(|| w.to_string(), |f| self.0.join(f).display().to_string())
        });
        itk_cli::run_from(std::iter::once("itk".to_string()).chain(words), &mut out)?;
        Ok(String::from_utf8(out).unwrap())
    }

    fn ok(&self, line: &str) -> String {
        self.run(line).unwrap_or_else(|e| panic!("{line}: {e}"))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_pipeline_from_phantom_to_overlap() {
    let s = Scratch::new("pipeline");
    s.ok("fake head-ct @head.nii.gz --size 48,48,24 --labels @truth.nrrd");
    let info = s.ok("info @head.nii.gz --stats");
    assert!(info.contains("size:      48 48 24"), "{info}");
    assert!(info.contains("type:      i16"), "{info}");
    s.ok("filter threshold @head.nii.gz @bone.mha --lower 500");
    s.ok("segment connected @bone.mha @parts.nrrd --min-size 10");
    let table = s.ok("compare @bone.mha @truth.nrrd");
    assert!(table.contains("dice"), "{table}");
    s.ok("filter window @head.nii.gz @window.nrrd --center 40 --width 80");
    s.ok("filter slice @window.nrrd @slice.png");
    assert!(s.ok("info @slice.png").contains("size:      48 48"));
    s.ok("filter median @head.nii.gz @m.nrrd");
    s.ok("filter gaussian @head.nii.gz @g.nrrd --sigma 1");
    s.ok("filter gradient @head.nii.gz @gm.nrrd");
    s.ok("filter laplacian @head.nii.gz @l.nrrd");
    s.ok("filter mean @head.nii.gz @mean.nrrd");
    s.ok("filter rescale @head.nii.gz @r.nrrd --min -1 --max 1");
    s.ok("filter resample @head.nii.gz @rs.nrrd --spacing 5,5,8");
    s.ok("filter crop @head.nii.gz @c.nrrd --start 1,1,1 --size 8,8,8");
    s.ok("filter shrink @head.nii.gz @s.nrrd --factor 2,2,2");
    s.ok("filter flip @head.nii.gz @f.nrrd --axis 0");
    s.ok("filter mip @head.nii.gz @mip.nrrd");
    s.ok("segment otsu @head.nii.gz @o.nrrd");
    s.ok("segment grow @head.nii.gz @gr.nrrd --seed 24,24,12 --lower 0 --upper 60");
    s.ok("segment morphology close @bone.mha @close.nrrd");
    s.ok("segment fill-holes @bone.mha @filled.nrrd");
    s.ok("convert @head.nii.gz @u8.mha --type u8 --compress");
}

#[test]
fn register_and_apply() {
    let s = Scratch::new("register");
    s.ok("fake sphere @fixed.nrrd --size 40,40");
    s.ok("filter gaussian @fixed.nrrd @smooth.nrrd --sigma 2");
    let report = s.ok(
        "register @smooth.nrrd @smooth.nrrd --kind translation -o @out.nrrd --transform-out @t.tfm",
    );
    assert!(report.contains("parameters: 0 0"), "{report}");
    s.ok("apply --reference @smooth.nrrd --transform @t.tfm @smooth.nrrd @applied.nrrd");
}

#[test]
fn dicom_series_in_and_out() {
    let s = Scratch::new("dicom");
    s.ok("fake chest-ct @series --size 32,32,8 --dicom");
    assert!(s.ok("info @series").contains("size:      32 32 8"));
    s.ok("convert @series @volume.nii.gz");

    // With a second series beside the first, one has to be named.
    s.ok("fake chest-ct @other --size 16,16,4 --dicom");
    for slice in std::fs::read_dir(s.0.join("other")).unwrap() {
        let path = slice.unwrap().path();
        let name = format!("other-{}", path.file_name().unwrap().to_str().unwrap());
        std::fs::rename(&path, s.0.join("series").join(name)).unwrap();
    }
    let error = s.run("info @series").unwrap_err().to_string();
    let (_, listed) = error.split_once("choose one of ").unwrap();
    let uids: Vec<&str> = listed.split(", ").collect();
    assert_eq!(uids.len(), 2, "{error}");
    let sizes: Vec<String> = uids
        .iter()
        .map(|uid| s.ok(&format!("info @series --series {uid}")))
        .collect();
    assert_ne!(sizes[0], sizes[1]);
    s.ok(&format!("convert @series @chosen.nii --series {}", uids[0]));
    for (input, expected) in [
        ("series", "no matching DICOM images"),
        ("volume.nii.gz", "not a file"),
        ("absent", "absent"),
    ] {
        let line = format!("info @{input} --series 2.25.1");
        let error = s.run(&line).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
        assert!(
            error.contains(&s.0.join(input).display().to_string()),
            "{error}"
        );
    }
}

#[test]
fn rescaling_to_a_range_that_is_not_finite_is_an_error() {
    let s = Scratch::new("rescale");
    s.ok("fake sphere @a.nrrd --size 8,8,8");
    for range in ["--min nan --max 1", "--min 0 --max inf"] {
        let e = s.run(&format!("filter rescale @a.nrrd @b.nrrd {range}"));
        assert!(e.unwrap_err().to_string().contains("finite"), "{range}");
    }
}

#[test]
fn errors_are_reported() {
    let s = Scratch::new("errors");
    assert!(s.run("info @missing.nii").is_err());
    assert!(s.run("filter threshold @missing.nii @out.nii").is_err());
    assert!(s.run("nonsense").is_err());
    s.ok("fake checkerboard @c.png");
    assert!(s.run("fake checkerboard @c.png --labels @l.nrrd").is_err());
    assert!(s.run("fake head-ct @h.nrrd --size 4,4").is_err());
}

#[test]
fn a_bare_subcommand_prints_its_help_and_succeeds() {
    let run = |arguments: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_itk-cli"))
            .args(arguments)
            .output()
            .unwrap()
    };
    for command in ["fake", "filter", "segment"] {
        let (bare, help) = (run(&[command]), run(&[command, "--help"]));
        assert!(bare.status.success(), "{command}");
        assert!(bare.stderr.is_empty(), "{command}");
        assert_eq!(bare.stdout, help.stdout, "{command}");
        assert!(
            String::from_utf8(bare.stdout)
                .unwrap()
                .contains(&format!("Usage: itk {command}"))
        );
    }
    // A command that is only half there is still a mistake.
    assert!(!run(&["fake", "sphere"]).status.success());
    assert!(!run(&["filter", "median"]).status.success());
}

#[test]
fn a_bare_command_prints_the_help_and_succeeds() {
    let run = |arguments: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_itk-cli"))
            .args(arguments)
            .output()
            .unwrap()
    };
    let (bare, help) = (run(&[]), run(&["--help"]));
    assert!(bare.status.success());
    assert!(bare.stderr.is_empty());
    assert_eq!(bare.stdout, help.stdout);
    assert!(
        String::from_utf8(bare.stdout)
            .unwrap()
            .contains("Usage: itk")
    );
}
