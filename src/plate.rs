//! Float plate prep uses the same isolated interpreter, read-only media roots,
//! output checks and progress protocol as grading.
use crate::{api::Run, grade};
use anyhow::{Result, ensure};
use clap::Args;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

#[derive(Debug, Args, Deserialize, Serialize, JsonSchema)]
struct Sequence {
    /// Float or half EXR plate or comp. Use #### for a numbered sequence.
    #[arg(long)]
    source: PathBuf,
    /// First source file number, inclusive.
    #[arg(long, allow_negative_numbers = true)]
    first: i32,
    /// Last source file number, inclusive.
    #[arg(long, allow_negative_numbers = true)]
    last: i32,
    /// Fresh output directory. Optional for dry_run.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Preflight the inputs and settings without rendering.
    #[arg(long)]
    #[serde(default)]
    dry_run: bool,
}

impl Sequence {
    fn check(&mut self) -> Result<()> {
        grade::check_output(&mut self.output, self.dry_run, "plate")
    }
}

fn temporal() -> String {
    "temporal".into()
}
fn denoise_strength() -> f32 {
    0.75
}
fn radius() -> u32 {
    2
}
fn cpu() -> String {
    "cpu".into()
}
fn steps() -> u32 {
    300
}
fn regrain_strength() -> f32 {
    1.0
}

#[derive(Debug, Args, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Denoise {
    #[command(flatten)]
    #[serde(flatten)]
    sequence: Sequence,
    /// Source domain, linear for scene-linear plates or graded for finished images.
    #[arg(long, value_parser = ["linear", "graded"])]
    domain: String,
    /// Actual source encoding and gamut, e.g. ACEScg. No display transform is applied.
    #[arg(long)]
    input_space: String,
    /// temporal, spatial, neural or paired. Test the neural method on a short interval first.
    #[arg(long, default_value_t = temporal(), value_parser = ["temporal", "spatial", "neural", "paired"])]
    #[serde(default = "temporal")]
    method: String,
    /// Aligned grain-off render. Used directly with paired, or as the supervised
    /// target for neural with save_checkpoint.
    #[arg(long)]
    clean_source: Option<PathBuf>,
    /// Save a local FP32 mixer checkpoint for each neural training segment.
    #[arg(long)]
    #[serde(default)]
    save_checkpoint: bool,
    /// Run a saved rotoisfun mixer without fitting. Local .safetensors file.
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    /// Fraction of estimated noise to remove, 0 to 1.
    #[arg(long, default_value_t = denoise_strength())]
    #[serde(default = "denoise_strength")]
    strength: f32,
    /// Temporal radius in frames on each side.
    #[arg(long, default_value_t = radius())]
    #[serde(default = "radius")]
    radius: u32,
    /// Noise standard deviation in source units.
    #[arg(long)]
    sigma: Option<f32>,
    /// Flat noise sample x,y,width,height relative to the data window.
    #[arg(long)]
    patch: Option<String>,
    /// First frame of a new shot. Repeat --cut at each boundary.
    #[arg(long = "cut", allow_negative_numbers = true)]
    #[serde(default)]
    cuts: Vec<i32>,
    /// Neural execution device, cpu or cuda.
    #[arg(long, default_value_t = cpu(), value_parser = ["cpu", "cuda"])]
    #[serde(default = "cpu")]
    device: String,
    /// Neural training steps.
    #[arg(long, default_value_t = steps())]
    #[serde(default = "steps")]
    steps: u32,
}

impl Run for Denoise {
    fn run(self) -> Result<Value> {
        self.with_progress(Arc::default())
    }
}

impl Denoise {
    pub fn with_progress(mut self, progress: Arc<Mutex<String>>) -> Result<Value> {
        self.sequence.check()?;
        // serde_json encodes non-finite floats as null, which would silently
        // change an explicit noise estimate into automatic profiling.
        ensure!(
            self.sigma.is_none_or(f32::is_finite),
            "sigma must be finite"
        );
        ensure!(self.strength.is_finite(), "strength must be finite");
        let mut req = serde_json::to_value(self)?;
        req["action"] = json!("denoise");
        grade::Worker::Plate.run(req, progress)
    }
}

#[derive(Debug, Args, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Regrain {
    #[command(flatten)]
    #[serde(flatten)]
    sequence: Sequence,
    /// Signed residual EXR sequence from denoise, aligned to the source.
    #[arg(long)]
    residual: PathBuf,
    /// Multiplier for the residual. Use 1 for the original amount.
    #[arg(long, default_value_t = regrain_strength())]
    #[serde(default = "regrain_strength")]
    strength: f32,
    /// Optional aligned coverage EXR sequence. White adds the residual.
    #[arg(long)]
    mask: Option<PathBuf>,
}

impl Run for Regrain {
    fn run(self) -> Result<Value> {
        self.with_progress(Arc::default())
    }
}

impl Regrain {
    pub fn with_progress(mut self, progress: Arc<Mutex<String>>) -> Result<Value> {
        self.sequence.check()?;
        ensure!(self.strength.is_finite(), "strength must be finite");
        let mut req = serde_json::to_value(self)?;
        req["action"] = json!("regrain");
        grade::Worker::Plate.run(req, progress)
    }
}
