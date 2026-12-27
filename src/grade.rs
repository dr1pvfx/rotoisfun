//! Raster-only grading prep. Resolve calls and model/config roots are selected
//! at process startup. A conform supplies shot data, never executable code.
use crate::{api::Run, ocio, store};
use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, Mutex, OnceLock},
};

#[derive(Args, Default)]
pub struct Options {
    /// Trusted Blender executable for native matchmove .blend and .abc export.
    #[arg(long, global = true)]
    blender: Option<PathBuf>,
    /// Grading, plate prep, matchmove and HDRI interpreter. Defaults to ROTOISFUN_GRADE_PYTHON or --ocio-python.
    #[arg(long, global = true)]
    grade_python: Option<PathBuf>,
    /// Trusted local grading models. See guide grading.
    #[arg(long, global = true)]
    grade_models: Option<PathBuf>,
    /// Trusted local depth weights. Defaults to ROTOISFUN_DEPTH_MODELS or grade-models.
    #[arg(long, global = true)]
    depth_models: Option<PathBuf>,
    /// Additional read-only source media root for MCP grading and plate prep. Repeat for more volumes.
    #[arg(long, global = true)]
    grade_media: Vec<PathBuf>,
    /// Enable the live Resolve bridge for this MCP server. Link still requires apply=true.
    #[arg(long, global = true)]
    enable_resolve: bool,
    /// External Python interpreter with Resolve scripting support.
    #[arg(long, global = true)]
    resolve_python: Option<PathBuf>,
}
static OPTIONS: OnceLock<Options> = OnceLock::new();
pub fn register(mut opts: Options) -> Result<()> {
    if opts.blender.is_none() {
        opts.blender = std::env::var_os("ROTOISFUN_BLENDER").map(PathBuf::from);
    }
    if let Some(bin) = &mut opts.blender {
        *bin = bin.canonicalize().context("locating Blender executable")?;
        ensure!(bin.is_file(), "expected Blender executable");
    }
    if opts.grade_python.is_none() {
        opts.grade_python = std::env::var_os("ROTOISFUN_GRADE_PYTHON").map(PathBuf::from);
    }
    if opts.depth_models.is_none() {
        opts.depth_models = std::env::var_os("ROTOISFUN_DEPTH_MODELS").map(PathBuf::from);
    }
    for p in opts
        .grade_media
        .iter_mut()
        .chain(opts.grade_models.iter_mut())
        .chain(opts.depth_models.iter_mut())
    {
        *p = p
            .canonicalize()
            .with_context(|| format!("locating {}", p.display()))?;
        ensure!(p.is_dir(), "expected a grading directory");
    }
    for p in opts
        .grade_python
        .iter_mut()
        .chain(opts.resolve_python.iter_mut())
    {
        *p = std::path::absolute(&*p)?;
    }
    ensure!(OPTIONS.set(opts).is_ok(), "grading already initialized");
    Ok(())
}

#[derive(Debug, Args, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Resolve {
    /// inventory reads the active edit. link checks a delivery or attaches external mattes.
    #[arg(value_parser=["inventory","link"])]
    action: String,
    /// Optional new file for the inventory.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Path to the delivery.json written by grade_prep.
    #[arg(long)]
    delivery: Option<PathBuf>,
    /// clip (default) or timeline.
    #[arg(long)]
    mode: Option<String>,
    /// master (default), packs or all.
    #[arg(long)]
    selection: Option<String>,
    /// Add verified matte references to the open project. Omit for read-only preflight.
    #[serde(default)]
    #[arg(long)]
    apply: bool,
    /// Acknowledge the reported manual matte offset step for trimmed clips.
    #[serde(default)]
    #[arg(long)]
    accept_manual_alignment: bool,
}

fn options() -> Result<&'static Options> {
    OPTIONS.get().context("missing grading runtime")
}

fn host(request: Value) -> Result<Value> {
    let opts = options()?;
    // Resolve exposes a single active project and no transactional batch API.
    // Avoid two background requests interleaving their checks and additions.
    static BRIDGE: Mutex<()> = Mutex::new(());
    let _guard = BRIDGE
        .lock()
        .map_err(|_| anyhow::anyhow!("Resolve bridge unavailable"))?;
    ensure!(
        store::root().is_none() || opts.enable_resolve,
        "start this MCP server with --enable-resolve for live Resolve access"
    );
    let mut cmd = Command::new(
        opts.resolve_python
            .as_deref()
            .unwrap_or_else(|| Path::new("python3")),
    );
    cmd.env_remove("ROTOISFUN_ROOT");
    if let Some(root) = store::root() {
        cmd.env("ROTOISFUN_ROOT", root);
    }
    let temp = tempfile::tempdir()?;
    let script = temp.path().join("resolve_grade.py");
    fs::write(&script, include_bytes!("../hosts/resolve_grade.py"))?;
    let mut child = cmd
        .arg("-B")
        .arg(script)
        .arg("--stdio")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("starting Resolve Python")?;
    let written = serde_json::to_writer(child.stdin.take().unwrap(), &request);
    let response = child.wait_with_output()?;
    ensure!(
        response.status.success(),
        "Resolve: {}",
        String::from_utf8_lossy(&response.stderr)
    );
    written?;
    serde_json::from_slice(&response.stdout).context("invalid reply from Resolve")
}
impl Run for Resolve {
    fn run(self) -> Result<Value> {
        match self.action.as_str() {
            "inventory" => {
                ensure!(
                    self.delivery.is_none()
                        && self.mode.is_none()
                        && self.selection.is_none()
                        && !self.apply
                        && !self.accept_manual_alignment,
                    "inventory is read-only and accepts only output"
                );
                let doc = host(json!({"action":"inventory"}))?;
                if let Some(file) = self.output {
                    let file = store::resolve(&file)?;
                    ensure!(
                        file.extension().is_some_and(|s| s == "json"),
                        "use a new JSON path"
                    );
                    let mut temp =
                        tempfile::NamedTempFile::new_in(file.parent().context("missing parent")?)?;
                    serde_json::to_writer_pretty(&mut temp, &doc)?;
                    temp.persist_noclobber(&file)?;
                    return Ok(
                        json!({"output":file,"timeline_id":doc["timeline_id"],"fps":doc["fps"],
                        "shots":doc["shots"].as_array().map(Vec::len),"unsupported":doc["unsupported"]}),
                    );
                }
                Ok(doc)
            }
            "link" => {
                ensure!(
                    self.output.is_none(),
                    "link takes a delivery file, not output"
                );
                let path =
                    store::resolve(self.delivery.as_deref().context("missing delivery.json")?)?;
                ensure!(path.is_file(), "missing delivery.json");
                host(
                    json!({"action":"link","delivery":path,"mode":self.mode.as_deref().unwrap_or("clip"),
                    "selection":self.selection.as_deref().unwrap_or("master"),"apply":self.apply,
                    "accept_manual_alignment":self.accept_manual_alignment}),
                )
            }
            _ => bail!("choose inventory or link"),
        }
    }
}

fn beauty() -> String {
    "beauty".into()
}
fn source_mode() -> String {
    "source".into()
}
fn half() -> u8 {
    16
}
fn config() -> String {
    "ocio://studio-config-latest".into()
}

#[derive(Debug, Args, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Grade {
    /// Saved Resolve inventory or a local version 1 grading manifest.
    #[arg(long)]
    conform: Option<PathBuf>,
    /// Read the currently open Resolve timeline instead of a manifest.
    #[arg(long)]
    #[serde(default)]
    current: bool,
    /// A single movie, image or numbered sequence instead of a conform.
    #[arg(long)]
    source: Option<PathBuf>,
    /// Inclusive source file numbers, zero-based decode indices for a movie.
    #[arg(long)]
    first: Option<i32>,
    #[arg(long)]
    last: Option<i32>,
    #[arg(long)]
    fps: Option<f64>,
    /// New directory for multichannel EXRs, QC and delivery.json. Optional for dry_run.
    #[arg(long)]
    output: Option<PathBuf>,
    /// beauty, people, depth for depth only, or custom for supplied masks.
    #[arg(long, default_value = "beauty")]
    #[serde(default = "beauty")]
    preset: String,
    /// masks, source (unchanged decoded RGBA), or convert (OCIO RGB and unchanged A).
    #[arg(long, default_value = "source")]
    #[serde(default = "source_mode")]
    mode: String,
    /// 16 (half) or 32 (float) for all delivered planes.
    #[arg(long, default_value_t = 16)]
    #[serde(default = "half")]
    bits: u8,
    /// Optional additional RGB carrier sequences, three masks per sequence.
    #[arg(long)]
    #[serde(default)]
    packs: bool,
    /// Select shot IDs from the conform. Repeat --shot for multiple shots.
    #[arg(long = "shot")]
    #[serde(default)]
    shots: Vec<String>,
    /// Keep a subset of named channels in this order. Repeat --channel.
    #[arg(long = "channel")]
    #[serde(default)]
    channels: Vec<String>,
    /// Cover full underlying source clips for clip-relative alignment.
    #[arg(long)]
    #[serde(default)]
    full_media: bool,
    /// Explicitly omit unsupported Resolve items, listing them in the report.
    #[arg(long)]
    #[serde(default)]
    skip_unsupported: bool,
    /// Check inputs, model availability, color settings and budget without inference or writes.
    #[arg(long)]
    #[serde(default)]
    dry_run: bool,
    /// Built-in OCIO URI or show for the trusted startup config.
    #[arg(long,default_value_t=config())]
    #[serde(default = "config")]
    config: String,
    /// Camera or plate encoding. Auto reads trusted tags, use rec709 for finished SDR or an OCIO name for log.
    #[arg(long)]
    input_space: Option<String>,
    /// Required for conversion. Examples include ACEScg and ACES2065-1.
    #[arg(long)]
    target_space: Option<String>,
    /// Optional OCIO viewing pair for inference only.
    #[arg(long)]
    display: Option<String>,
    #[arg(long)]
    view: Option<String>,
    /// Metric depth. vda-small, v2-indoor/outdoor, da3-metric, metric-anything, depth-pro[-hf], depth-pro-2-s/b/l/h or exr.
    #[arg(long)]
    depth_model: Option<String>,
    /// Existing aligned EXR with positive Z in meters. Use #### for a sequence.
    #[arg(long)]
    depth_source: Option<PathBuf>,
    /// EXR Z channel name for supplied metric maps (default Z).
    #[arg(long)]
    depth_channel: Option<String>,
    /// First source depth file number, default follows plate frame numbering.
    #[arg(long)]
    depth_first: Option<i32>,
    /// Calibrated horizontal focal length in pixels at the input resolution.
    #[arg(long)]
    depth_focal_px: Option<f64>,
    /// Inference device. auto, cpu, cuda or mps.
    #[arg(long)]
    depth_device: Option<String>,
    /// VDA/V2 short side or DA3 long side in pixels, multiple of 14. Delivery retains original resolution.
    #[arg(long)]
    depth_size: Option<u32>,
    /// VDA encoder frames per batch, 1..32. The temporal network still sees all 32 frames.
    #[arg(long)]
    depth_encoder_batch: Option<u32>,
    /// VDA inference precision, fp32 by default. fp16 and bf16 require explicit CUDA.
    #[arg(long)]
    depth_precision: Option<String>,
    /// Video window. Apple Depth Pro 2 uses 1..64 (default 16), vda-small always uses 32.
    #[arg(long)]
    depth_window: Option<u32>,
    /// Overlap between video windows. vda-small uses 10, DP2 defaults to min(4, window/4).
    #[arg(long)]
    depth_overlap: Option<u32>,
    /// Motion-compensated post-filter 0..1. Defaults to 0 for video models and supplied Z, 0.6 otherwise.
    #[arg(long)]
    depth_strength: Option<f32>,
    /// Independent mask layer to compare with raw Z. Adds depth_candidate and depth_disagree.
    #[arg(long)]
    depth_hint: Option<String>,
    /// Radius around the mask edge for depth hints in plate pixels (1..32, default 6).
    #[arg(long)]
    depth_hint_radius: Option<u32>,
    /// Near/mid transition in meters, default 2.
    #[arg(long)]
    depth_near: Option<f32>,
    /// Mid/far transition in meters, default 8.
    #[arg(long)]
    depth_far: Option<f32>,
    /// Soft transition half-width in meters, default 0.25.
    #[arg(long)]
    depth_feather: Option<f32>,
    /// Confirm a display-ready Rec.709 input. Exclusive with input_space.
    #[arg(long)]
    #[serde(default)]
    display_ready: bool,
}

pub(crate) fn bundle(script_dir: &Path) -> Result<()> {
    for (name, data) in [
        (
            "source_render.py",
            include_str!("../helpers/source_render.py"),
        ),
        ("depth_job.py", include_str!("../helpers/depth_job.py")),
        ("depth_hints.py", include_str!("../helpers/depth_hints.py")),
        ("depth_video.py", include_str!("../helpers/depth_video.py")),
        ("depth_v2.py", include_str!("../helpers/depth_v2.py")),
        ("depth_ma.py", include_str!("../helpers/depth_ma.py")),
        (
            "depth_models.py",
            include_str!("../helpers/depth_models.py"),
        ),
        (
            "depth_temporal.py",
            include_str!("../helpers/depth_temporal.py"),
        ),
        ("grade_prep.py", include_str!("../helpers/grade_prep.py")),
        ("plate_prep.py", include_str!("../helpers/plate_prep.py")),
        (
            "plate_filter.py",
            include_str!("../helpers/plate_filter.py"),
        ),
        ("plate_ai.py", include_str!("../helpers/plate_ai.py")),
        ("grade_exr.py", include_str!("../helpers/grade_exr.py")),
        (
            "grade_beauty.py",
            include_str!("../helpers/grade_beauty.py"),
        ),
        ("ocio_plate.py", include_str!("../helpers/ocio_plate.py")),
        ("model_color.py", include_str!("../helpers/model_color.py")),
        (
            "model_display.py",
            include_str!("../helpers/model_display.py"),
        ),
    ] {
        fs::write(script_dir.join(name), data)?;
    }
    Ok(())
}

pub(crate) fn interpreter() -> Option<&'static Path> {
    OPTIONS.get().and_then(|o| o.grade_python.as_deref())
}

fn runtime(script_dir: &Path, script: &str) -> Result<Command> {
    bundle(script_dir)?;
    let opts = options()?;
    let mut cmd = Command::new(opts.grade_python.as_deref().unwrap_or(ocio::python()));
    cmd.args(["-I", "-B"])
        .arg(script_dir.join(script))
        .env_remove("ROTOISFUN_ROOT")
        .env_remove("ROTOISFUN_OCIO_CONFIG")
        .env(
            "ROTOISFUN_GRADE_MEDIA",
            serde_json::to_string(&opts.grade_media)?,
        );
    if let Some(root) = store::root() {
        cmd.env("ROTOISFUN_ROOT", root);
    }
    if let Some(p) = ocio::show() {
        cmd.env("ROTOISFUN_OCIO_CONFIG", p);
    }
    if let Some(p) = &opts.grade_models {
        cmd.env("ROTOISFUN_GRADE_MODELS", p);
    }
    if let Some(p) = &opts.depth_models {
        cmd.env("ROTOISFUN_DEPTH_MODELS", p);
    }
    cmd.env_remove("ROTOISFUN_BLENDER");
    if let Some(p) = &opts.blender {
        cmd.env("ROTOISFUN_BLENDER", p);
    }
    Ok(cmd)
}

impl Run for Grade {
    fn run(self) -> Result<Value> {
        self.with_progress(Arc::default())
    }
}
impl Grade {
    pub fn depth_only(mut self) -> Self {
        self.preset = "depth".to_owned();
        self
    }

    pub fn with_progress(mut self, progress: Arc<Mutex<String>>) -> Result<Value> {
        *progress.lock().unwrap() = "reading grading conform".into();
        ensure!(
            usize::from(self.current)
                + usize::from(self.conform.is_some())
                + usize::from(self.source.is_some())
                == 1,
            "supply one of conform, current or source"
        );
        ensure!(
            self.source.is_some()
                || (self.first.is_none() && self.last.is_none() && self.fps.is_none()),
            "first, last and fps are only for a single source"
        );
        check_output(&mut self.output, self.dry_run, "grading")?;
        let doc = if self.current {
            Some(host(json!({"action":"inventory"}))?)
        } else if let Some(file) = &mut self.conform {
            *file = store::resolve(file)?;
            ensure!(
                file.is_file() && file.metadata()?.len() <= 32 * 1024 * 1024,
                "use a local conform JSON up to 32 MiB"
            );
            Some(serde_json::from_slice(&fs::read(file)?)?)
        } else {
            None
        };
        let mut req = serde_json::to_value(self)?;
        req["inventory"] = json!(doc);
        Worker::Grading.run(req, progress)
    }
}

pub(crate) fn check_output(output: &mut Option<PathBuf>, dry_run: bool, kind: &str) -> Result<()> {
    ensure!(
        dry_run || output.is_some(),
        "use a new {kind} output directory"
    );
    if let Some(out) = output {
        *out = store::resolve(out)?;
        ensure!(
            !out.try_exists()? && !out.is_symlink(),
            "choose a new {kind} output directory"
        );
    }
    Ok(())
}

pub(crate) enum Worker {
    Grading,
    Plate,
    Hdri,
    Matchmove,
}

impl Worker {
    pub(crate) fn run(self, req: Value, progress: Arc<Mutex<String>>) -> Result<Value> {
        let temp = tempfile::tempdir()?;
        self.run_in(temp.path(), &req, progress)
    }

    pub(crate) fn run_in(
        self,
        directory: &Path,
        req: &Value,
        progress: Arc<Mutex<String>>,
    ) -> Result<Value> {
        let (script, kind, guide) = match self {
            Self::Grading => ("grade_prep.py", "grading", "grading"),
            Self::Plate => ("plate_prep.py", "plate", "denoise"),
            Self::Matchmove => ("matchmove.py", "matchmove", "matchmove"),
            Self::Hdri => ("hdri.py", "HDRI", "hdri"),
        };
        let mut cmd = runtime(directory, script)?;
        let mut proc = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("starting {kind} Python, see guide {guide}"))?;
        let written = serde_json::to_writer(proc.stdin.take().unwrap(), req);
        let reader = BufReader::new(proc.stdout.take().unwrap());
        let mut result = None;
        let mut error = None;
        for line in reader.lines() {
            let line = line?;
            if let Some(body) = line.strip_prefix("RIF:") {
                let item: Value = serde_json::from_str(body)?;
                if let Some(stage) = item["stage"].as_str() {
                    *progress.lock().unwrap() = stage.to_owned();
                }
                if let Some(reason) = item["error"].as_str() {
                    error = Some(reason.to_owned());
                }
                if let Some(summary) = item.get("result") {
                    result = Some(summary.clone());
                }
            }
        }
        let status = proc.wait()?;
        if let Some(message) = error {
            bail!("{kind} prep: {message}");
        }
        ensure!(
            status.success(),
            "{kind} process failed ({status}). Check --grade-python and local diagnostics"
        );
        written?;
        result.with_context(|| format!("missing {kind} report"))
    }
}

mod preview;
pub use preview::Preview;
