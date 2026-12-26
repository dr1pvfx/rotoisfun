//! Join verified render planes to decoded original RGBA while the delivery
//! still lives in a private staging directory. Never use a display transform.
use crate::{grade, ocio, store};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[derive(Serialize)]
pub(crate) struct Request<'a> {
    pub source: &'a str,
    pub manifest: Option<PathBuf>,
    pub project_first: i32,
    pub first: i32,
    pub last: i32,
    pub width: u32,
    pub height: u32,
    pub channel: Option<&'a str>,
    pub stage: &'a Path,
    pub float: bool,
    pub fps: f64,
    pub origin: Option<[i32; 2]>,
    pub pixel_aspect: Option<f32>,
}

#[derive(Deserialize, Serialize)]
pub(crate) struct Report {
    origin: [i32; 2],
    pixel_aspect: f32,
    float: bool,
    source_rgba: bool,
    channels: Vec<String>,
    pub verified_files: usize,
}

impl Request<'_> {
    pub fn run(self) -> Result<Report> {
        let bundle = tempfile::tempdir()?;
        grade::bundle(bundle.path())?;
        let mut cmd = Command::new(ocio::python());
        cmd.args(["-I", "-B"])
            .arg(bundle.path().join("source_render.py"))
            .env_remove("ROTOISFUN_ROOT")
            .env_remove("ROTOISFUN_GRADE_MEDIA")
            .env_remove("ROTOISFUN_OCIO_CONFIG")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(root) = store::root() {
            cmd.env("ROTOISFUN_ROOT", root);
        }
        let mut child = cmd
            .spawn()
            .context("starting source RGBA worker, check --ocio-python")?;
        let sent = serde_json::to_writer(child.stdin.take().unwrap(), &self);
        let output = child.wait_with_output()?;
        ensure!(
            output.status.success(),
            "source RGBA render failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        sent?;
        let report: Report =
            serde_json::from_slice(&output.stdout).context("invalid source RGBA report")?;
        ensure!(
            report.source_rgba
                && report.float == self.float
                && report.verified_files == (self.last - self.first + 1) as usize
                && report.pixel_aspect.is_finite()
                && report.pixel_aspect > 0.
                && !report.channels.is_empty(),
            "incomplete source RGBA verification"
        );
        Ok(report)
    }
}
