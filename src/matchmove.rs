//! One isolated camera/reconstruction worker per shot. Only server startup may
//! select executables. Roto coverage is evaluated by the native renderer.
use crate::{api::Run, grade, render, store};
use anyhow::{Context, Result, ensure};
use clap::Args;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::PathBuf,
    sync::{Arc, Mutex},
};

#[derive(Debug, Args, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Matchmove {
    /// Single uncut movie, image or #### sequence.
    #[arg(long)]
    source: PathBuf,
    /// First source frame (movies start at zero). Supply last for sequences.
    #[arg(long)]
    first: Option<u32>,
    #[arg(long)]
    last: Option<u32>,
    #[arg(long)]
    fps: Option<f64>,
    /// Fresh destination for maps, camera, geometry and QC.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Local lens profile JSON. See guide matchmove for calibration samples and keyframes.
    #[arg(long)]
    lens: Option<PathBuf>,
    /// Spherical or anamorphic. Auto picks from squeeze and available calibration.
    #[arg(long)]
    optics: Option<String>,
    /// Horizontal desqueeze (2.0 for a 2x capture). Defaults to source pixel aspect.
    #[arg(long)]
    squeeze: Option<f64>,
    /// Focal length in square pixels after horizontal desqueeze.
    #[arg(long)]
    focal_px: Option<f64>,
    /// Width of the nominal desqueezed filmback in mm. Defaults to 36.
    #[arg(long)]
    sensor_width: Option<f64>,
    /// Checkerboard still or sequence matching the original raster.
    #[arg(long)]
    grid: Option<PathBuf>,
    /// Checkerboard internal columns x rows, e.g. 12x8.
    #[arg(long)]
    board: Option<String>,
    #[arg(long)]
    grid_first: Option<u32>,
    #[arg(long)]
    grid_last: Option<u32>,
    /// Skip automatic straight-line analysis (calibrated or pinhole only).
    #[arg(long)]
    #[serde(default)]
    no_auto_lens: bool,
    /// Extra margin as a fraction per side in addition to automatic full-gate overscan.
    #[arg(long)]
    overscan: Option<f64>,
    /// Export only lens maps and calibration, including single images.
    #[arg(long)]
    #[serde(default)]
    lens_only: bool,
    /// Write undistorted float EXRs in the input encoding.
    #[arg(long)]
    #[serde(default)]
    plates: bool,
    /// Optional .roto file. Use its alpha as holdout or choose project_channel.
    #[arg(long)]
    project: Option<PathBuf>,
    #[arg(long)]
    project_channel: Option<String>,
    /// Project frame aligned to first source frame (defaults to project start).
    #[arg(long)]
    project_first: Option<i32>,
    /// Additional holdout mask sequence, white excludes features.
    #[arg(long)]
    exclude: Option<PathBuf>,
    #[arg(long)]
    exclude_channel: Option<String>,
    /// First coverage file number for supplied exclusion and actor masks.
    #[arg(long)]
    mask_first: Option<u32>,
    /// Repeat NAME=path.####.png, NAME=file.####.exr::plane or NAME=@roto_channel.
    #[arg(long = "actor")]
    #[serde(default)]
    actors: Vec<String>,
    /// Actor label for a rigid transform fit (repeat for cars or props).
    #[arg(long)]
    #[serde(default)]
    rigid: Vec<String>,
    /// Registered raw-gate positive camera-axis Z in meters. Zero means unknown.
    #[arg(long)]
    depth_source: Option<PathBuf>,
    #[arg(long)]
    depth_first: Option<u32>,
    #[arg(long)]
    depth_channel: Option<String>,
    /// Alternatively infer on undistorted images with one installed metric depth model.
    #[arg(long)]
    depth_model: Option<String>,
    #[arg(long)]
    depth_device: Option<String>,
    #[arg(long)]
    depth_size: Option<u32>,
    #[arg(long)]
    depth_precision: Option<String>,
    #[arg(long)]
    depth_encoder_batch: Option<u32>,
    #[arg(long)]
    depth_strength: Option<f32>,
    /// Known displacement between first and last camera centers in meters.
    #[arg(long)]
    baseline_m: Option<f64>,
    /// Reference plate frame number (default middle frame).
    #[arg(long)]
    reference: Option<u32>,
    /// Reconstruction sampling interval in pixels (default scales with resolution).
    #[arg(long)]
    mesh_step: Option<u32>,
    /// Reconstruct and publish clean plate, coverage and unresolved holes.
    #[arg(long)]
    #[serde(default)]
    clean: bool,
    /// Do not reconstruct geometry, just export solved cameras and lens maps.
    #[arg(long)]
    #[serde(default)]
    camera_only: bool,
    /// Skip nonlinear bundle adjustment for a quick pass.
    #[arg(long)]
    #[serde(default)]
    no_refine: bool,
    /// Comma separated list for CLI or string array for MCP. usd,materialx,obj,nk,blender,houdini,blend,abc.
    #[arg(long = "format", value_delimiter = ',')]
    #[serde(default)]
    formats: Vec<String>,
    /// Input color encoding (see guide color). Use display_ready for finished SDR.
    #[arg(long)]
    input_space: Option<String>,
    #[arg(long)]
    config: Option<String>,
    #[arg(long)]
    #[serde(default)]
    display_ready: bool,
    /// Validate dimensions, sources, model installation and exports without rendering.
    #[arg(long)]
    #[serde(default)]
    dry_run: bool,
}

impl Run for Matchmove {
    fn run(self) -> Result<Value> {
        self.with_progress(Arc::default())
    }
}
impl Matchmove {
    pub fn with_progress(mut self, progress: Arc<Mutex<String>>) -> Result<Value> {
        *progress.lock().unwrap() = "checking matchmove inputs".into();
        if let Some(out) = &mut self.output {
            *out = store::resolve(out)?;
            ensure!(
                !out.try_exists()? && !out.is_symlink(),
                "choose a new matchmove output directory"
            );
        } else {
            ensure!(self.dry_run, "supply a fresh output directory");
        }
        ensure!(
            self.baseline_m.is_none_or(|v| v.is_finite() && v > 0.0)
                && self.fps.is_none_or(|v| v.is_finite() && v > 0.0),
            "baseline and frame rate must be finite and positive"
        );
        let temp = tempfile::tempdir()?;
        let base = temp.path();
        write_bundle(base)?;
        let mut req = serde_json::to_value(&self)?;
        if let Some(path) = &self.project {
            let p = store::load(path)?;
            let start = self.project_first.unwrap_or(p.first);
            let first = self.first.unwrap_or(0);
            let last = self.last.context("set last when using project masks")?;
            ensure!(
                last >= first
                    && start >= p.first
                    && i64::from(start) + i64::from(last - first) <= i64::from(p.last),
                "outside roto frame range"
            );
            let mut channels = vec![self.project_channel.as_deref().unwrap_or("alpha")];
            channels.extend(
                self.actors
                    .iter()
                    .filter_map(|s| s.split_once("=@").map(|(_, ch)| ch)),
            );
            channels.sort_unstable();
            channels.dedup();
            for name in &channels {
                ensure!(
                    *name == "alpha"
                        || p.shapes.iter().any(|s| s.channel == *name)
                        || p.rasters.iter().any(|s| s.channel == *name),
                    "unknown project channel {name}"
                );
            }
            req["roto"] = json!({"width":p.width,"height":p.height,"revision":p.revision,"channels":channels,"first":start});
            if !self.dry_run {
                for i in 0..=last - first {
                    *progress.lock().unwrap() =
                        format!("rendering holdout {}/{}", i + 1, last - first + 1);
                    let frame = render::render(&p, f64::from(start) + f64::from(i), 2, 0.)?;
                    for (n, channel) in channels.iter().enumerate() {
                        frame.gray_png(&base.join(format!("mask-{n}-{i}.png")), channel)?;
                    }
                }
            }
        } else {
            ensure!(
                self.project_channel.is_none() && self.project_first.is_none(),
                "project_channel and project_first require project"
            );
        }
        grade::Worker::Matchmove.run_in(base, &req, progress)
    }
}

fn write_bundle(base: &std::path::Path) -> Result<()> {
    for (name, src) in [
        ("matchmove.py", include_str!("../helpers/matchmove.py")),
        ("mm_lens.py", include_str!("../helpers/mm_lens.py")),
        ("mm_camera.py", include_str!("../helpers/mm_camera.py")),
        ("mm_scene.py", include_str!("../helpers/mm_scene.py")),
        ("mm_export.py", include_str!("../helpers/mm_export.py")),
        (
            "mm_materialx.py",
            include_str!("../helpers/mm_materialx.py"),
        ),
        ("mm_blender.py", include_str!("../helpers/mm_blender.py")),
    ] {
        fs::write(base.join(name), src)?;
    }
    Ok(())
}

/// Research code and checkpoints are selected locally by the operator. This
/// request is deliberately absent from the MCP schemas and job queue.
#[derive(Debug, Args, Serialize)]
pub struct VideoScene {
    /// Uncut, display-ready SDR movie, or the clip directory for cache.
    #[arg(long)]
    source: PathBuf,
    /// New directory for the portable scene and evidence.
    #[arg(long)]
    output: PathBuf,
    /// Use the regular solver, an offline research model, or a saved research run.
    #[arg(long, default_value="matchmove", value_parser=["matchmove","4danything","vggt","vggt-omega","cache"])]
    backend: String,
    /// Trusted 4DAnything checkout or VGGT-1B safetensors file.
    #[arg(long)]
    model: Option<PathBuf>,
    /// Take the first N frames. Never subsample a moving object silently.
    #[arg(long)]
    frames: Option<u32>,
    /// Object description for 4DAnything. Requires cached segmentation models.
    #[arg(long, conflicts_with = "masks")]
    prompt: Option<String>,
    /// Ordered folder of binary actor masks for 4DAnything.
    #[arg(long)]
    masks: Option<PathBuf>,
    /// Rate for an upstream cache without timing metadata.
    #[arg(long)]
    fps: Option<f64>,
    /// Measured displacement between first and last camera centers.
    #[arg(long)]
    baseline_m: Option<f64>,
    /// Projection grid spacing in pixels.
    #[arg(long)]
    mesh_step: Option<u32>,
}

impl Run for VideoScene {
    fn run(self) -> Result<Value> {
        ensure!(
            !self.output.try_exists()? && !self.output.is_symlink(),
            "choose a new video scene output directory"
        );
        ensure!(
            self.frames.is_none_or(|f| f >= 2),
            "need at least two frames"
        );
        ensure!(
            self.baseline_m.is_none_or(|v| v.is_finite() && v > 0.0)
                && self.fps.is_none_or(|v| v.is_finite() && v > 0.0),
            "baseline and frame rate must be finite and positive"
        );
        let temp = tempfile::tempdir()?;
        let base = temp.path();
        write_bundle(base)?;
        let mut req = serde_json::to_value(&self)?;
        if self.backend == "matchmove" {
            ensure!(
                self.model.is_none() && self.prompt.is_none() && self.masks.is_none(),
                "model, prompt and masks are research backend options"
            );
            req["last"] = json!(self.frames.map(|n| n - 1));
            req["display_ready"] = json!(true);
            req["formats"] = json!(["materialx"]);
        } else {
            fs::write(
                base.join("mm_research.py"),
                include_str!("../helpers/mm_research.py"),
            )?;
            fs::write(
                base.join("mm_infer.py"),
                include_str!("../helpers/mm_infer.py"),
            )?;
            fs::write(
                base.join("mm_decode_4d.py"),
                include_str!("../helpers/mm_decode_4d.py"),
            )?;
            req["research"] = json!(true);
        }
        grade::Worker::Matchmove.run_in(base, &req, Arc::default())
    }
}
