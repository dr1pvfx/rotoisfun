//! Typed calls shared by the CLI and the stdio MCP service.
use crate::{
    edit::{self, Edit},
    helpers, hosts, media,
    model::Project,
    render,
    store::{self, load, resolve, save, summary},
    trace,
};
use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use rayon::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs, path::PathBuf, time::Instant};

pub trait Run {
    fn run(self) -> Result<Value>;
}
fn first_frame() -> i32 {
    1
}
fn one() -> u32 {
    1
}
fn half() -> f64 {
    0.5
}
fn threshold() -> f32 {
    0.5
}
fn point_count() -> usize {
    48
}
fn alpha() -> String {
    "alpha".into()
}
fn overlay() -> String {
    "overlay".into()
}
fn max_size() -> u32 {
    1280
}
fn png() -> String {
    "png".into()
}

#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Init {
    pub project: PathBuf,
    /// Local movie, still, or sequence pattern (#### or %04d).
    #[arg(long)]
    pub source: Option<String>,
    #[arg(long)]
    width: Option<u32>,
    #[arg(long)]
    height: Option<u32>,
    #[arg(long, default_value_t = 1)]
    #[serde(default = "first_frame")]
    first: i32,
    #[arg(long)]
    last: Option<i32>,
    #[arg(long)]
    fps: Option<f64>,
    #[arg(long, default_value = "")]
    #[serde(default)]
    brief: String,
}
impl Run for Init {
    fn run(self) -> Result<Value> {
        let mut p = media::create(
            self.source,
            (self.width, self.height),
            self.first,
            self.last,
            self.fps,
            self.brief,
        )?;
        save(&self.project, &mut p, true)?;
        Ok(summary(&p))
    }
}
#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Inspect {
    project: PathBuf,
    /// Include all control points and keys. Omit for a compact inventory.
    #[arg(long)]
    #[serde(default)]
    full: bool,
    /// Return a single shape, optionally sampled at a frame.
    #[arg(long)]
    id: Option<String>,
    #[arg(long)]
    frame: Option<f64>,
}
impl Run for Inspect {
    fn run(self) -> Result<Value> {
        let p = load(&self.project)?;
        if let Some(id) = self.id {
            let s = p
                .shapes
                .iter()
                .find(|s| s.id == id)
                .context("shape not found")?;
            return Ok(if let Some(f) = self.frame {
                json!({"revision":p.revision,"id":id,"frame":f,"key":s.at(f)})
            } else {
                json!({"revision":p.revision,"shape":s})
            });
        }
        Ok(if self.full { json!(p) } else { summary(&p) })
    }
}
pub(crate) fn check(p: &Project, revision: u64) -> Result<()> {
    ensure!(
        p.revision == revision,
        "revision conflict: expected {revision}, found {}. Inspect and rebase",
        p.revision
    );
    Ok(())
}
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Apply {
    pub project: PathBuf,
    pub revision: u64,
    pub edits: Vec<Edit>,
}
impl Run for Apply {
    fn run(self) -> Result<Value> {
        let mut p = load(&self.project)?;
        check(&p, self.revision)?;
        edit::apply(&mut p, self.edits)?;
        save(&self.project, &mut p, false)?;
        Ok(summary(&p))
    }
}
#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[group(id = "ImageSettings")]
pub struct Preview {
    project: PathBuf,
    #[arg(long)]
    frame: i32,
    /// plate, overlay, alpha, black, white, gray, checker, inverse, edges, density, split, difference or overlap.
    #[arg(long, default_value = "overlay")]
    #[serde(default = "overlay")]
    view: String,
    #[arg(long, default_value = "alpha")]
    #[serde(default = "alpha")]
    channel: String,
    /// Optional [left, top, width, height] in full plate pixels, before resizing.
    #[arg(long, num_args = 4)]
    #[serde(default)]
    crop: Vec<u32>,
    /// Second channel for difference or overlap. Defaults to the same channel in reference.
    #[arg(long)]
    compare: Option<String>,
    /// Other .roto project for difference or overlap.
    #[arg(long)]
    reference: Option<PathBuf>,
    /// Longest edge in pixels. Zero for full size.
    #[arg(long, default_value_t = 1280)]
    #[serde(default = "max_size")]
    max: u32,
    #[arg(long, default_value_t = 1)]
    #[serde(default = "one")]
    samples: u32,
    #[arg(long, default_value_t = 0.5)]
    #[serde(default = "half")]
    shutter: f64,
}
impl Preview {
    pub fn image(self) -> Result<(Value, Vec<u8>)> {
        let p = load(&self.project)?;
        let comparison = matches!(self.view.as_str(), "difference" | "overlap");
        ensure!(
            comparison == (self.compare.is_some() || self.reference.is_some()),
            "difference and overlap require compare or reference. Other views do not take a comparison"
        );
        let reference = self.reference.as_deref().map(load).transpose()?;
        if let Some(other) = &reference {
            crate::matte_check::compatible(&p, other, self.frame, self.frame)?;
        }
        let crop = if self.crop.is_empty() {
            None
        } else {
            Some(
                self.crop
                    .as_slice()
                    .try_into()
                    .context("crop needs left, top, width, height")?,
            )
        };
        media::Review {
            view: &self.view,
            channel: &self.channel,
            max: self.max,
            samples: self.samples,
            shutter: self.shutter,
            crop,
            reference: reference.as_ref(),
            compare: self.compare.as_deref(),
        }
        .image(&p, self.frame)
    }
}
#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Trace {
    project: PathBuf,
    #[arg(long)]
    revision: u64,
    /// ID of a raster already attached via apply or assist.
    #[arg(long)]
    pub raster: String,
    /// New, unique shape name.
    #[arg(long)]
    pub id: String,
    #[arg(long)]
    pub channel: Option<String>,
    #[arg(long)]
    pub first: Option<i32>,
    #[arg(long)]
    pub last: Option<i32>,
    #[arg(long, default_value_t = 1)]
    #[serde(default = "one")]
    pub step: u32,
    #[arg(long, default_value_t = 48)]
    #[serde(default = "point_count")]
    pub points: usize,
    #[arg(long, default_value_t = 0.5)]
    #[serde(default = "threshold")]
    pub threshold: f32,
    /// Disable the original soft matte after tracing.
    #[arg(long)]
    #[serde(default)]
    pub mute_raster: bool,
}
impl Run for Trace {
    fn run(self) -> Result<Value> {
        let mut p = load(&self.project)?;
        check(&p, self.revision)?;
        let mut v = trace::trace(&mut p, &self)?;
        save(&self.project, &mut p, false)?;
        v["revision"] = json!(p.revision);
        Ok(v)
    }
}
#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Render {
    project: PathBuf,
    /// New directory for matte.NNNN.png or matte.NNNN.exr.
    #[arg(long)]
    output: PathBuf,
    /// png (16-bit RGBA), png-splits (16-bit grayscale folders), or exr (RGBA plus named *.A planes).
    #[arg(long, default_value = "png")]
    #[serde(default = "png")]
    format: String,
    /// Write 32-bit float EXR samples instead of half precision. Coverage stays linear.
    #[arg(long)]
    #[serde(default)]
    exr_float: bool,
    /// Full-canvas EXR display and data origin [x,y] from ocio prepare.
    #[arg(long, num_args = 2, allow_negative_numbers = true)]
    #[serde(default)]
    exr_origin: Vec<i32>,
    /// EXR pixel aspect ratio. Coordinates remain in stored pixels.
    #[arg(long)]
    pixel_aspect: Option<f32>,
    /// Select a single channel, otherwise PNG is union and EXR includes all.
    #[arg(long)]
    channel: Option<String>,
    #[arg(long)]
    first: Option<i32>,
    #[arg(long)]
    last: Option<i32>,
    /// Centered temporal samples, 1 disables motion blur.
    #[arg(long, default_value_t = 1)]
    #[serde(default = "one")]
    samples: u32,
    /// Exposure length in frames, 0.5 for a 180 degree shutter.
    #[arg(long, default_value_t = 0.5)]
    #[serde(default = "half")]
    shutter: f64,
    /// Withhold output if temporal QC flags any rendered matte (3+ frames).
    #[arg(long)]
    #[serde(default)]
    check_temporal: bool,
    /// Decode each PNG16 alpha or every EXR plane and compare with rendered coverage.
    #[arg(long)]
    #[serde(default)]
    verify: bool,
    /// Record the reason for rendering after a manual review of temporal flags.
    #[arg(long)]
    review_reason: Option<String>,
}
impl Run for Render {
    fn run(self) -> Result<Value> {
        let p = load(&self.project)?;
        let first = self.first.unwrap_or(p.first);
        let last = self.last.unwrap_or(p.last);
        p.range(first, last)?;
        ensure!(
            matches!(self.format.as_str(), "png" | "png-splits" | "exr"),
            "choose png, png-splits or exr"
        );
        let out = resolve(&self.output)?;
        ensure!(
            !self.exr_float || self.format == "exr",
            "exr_float requires exr format"
        );
        ensure!(
            self.format == "exr" || (self.exr_origin.is_empty() && self.pixel_aspect.is_none()),
            "exr_origin and pixel_aspect require exr format"
        );
        let layout = render::ExrLayout {
            origin: match self.exr_origin.as_slice() {
                [] => [0, 0],
                [x, y] if x.unsigned_abs() <= 100_000_000 && y.unsigned_abs() <= 100_000_000 => {
                    [*x, *y]
                }
                _ => bail!("expected EXR origin [x,y] within 100 million pixels"),
            },
            pixel_aspect: self.pixel_aspect.unwrap_or(1.),
        };
        ensure!(
            (1e-6..=1e6).contains(&layout.pixel_aspect),
            "invalid EXR pixel aspect"
        );
        if let Some(reason) = &self.review_reason {
            ensure!(
                !self.check_temporal && !reason.trim().is_empty() && reason.len() <= 4096,
                "use review_reason only after manual review, without check_temporal (1..4096 bytes)"
            );
        }
        ensure!(!out.exists(), "choose a new output directory");
        let parent = out.parent().context("missing parent")?;
        fs::create_dir_all(parent)?;
        let temp = tempfile::Builder::new()
            .prefix(".roto-render-")
            .tempdir_in(parent)?;
        let split = self.format == "png-splits";
        let mut folders = Vec::new();
        if split {
            ensure!(
                self.channel.is_none(),
                "png-splits writes every channel. Use png for a single RGBA matte"
            );
            folders.push(alpha());
            folders.extend(p.channels());
            for name in &folders {
                fs::create_dir(temp.path().join(name)).with_context(|| {
                    format!("creating split {name}. Check for case-insensitive name collisions")
                })?;
            }
        }
        let start = Instant::now();
        let verify = |path: &std::path::Path, plane: &[f32]| -> Result<()> {
            if !self.verify {
                return Ok(());
            }
            let file = image::open(path)?;
            ensure!(
                (file.width(), file.height()) == (p.width, p.height),
                "unexpected saved dimensions"
            );
            let (values, stride) = match &file {
                image::DynamicImage::ImageRgba16(img) if !split => (img.as_raw(), 4),
                image::DynamicImage::ImageLuma16(img) if split => (img.as_raw(), 1),
                _ => bail!("unexpected PNG format at {}", path.display()),
            };
            ensure!(
                values
                    .chunks_exact(stride)
                    .zip(plane)
                    .all(|(px, &a)| px[stride - 1] == (a * 65535. + 0.5) as u16),
                "saved alpha differs from render at {}",
                path.display()
            );
            Ok(())
        };
        let encode = |f: i32, frame: &render::Frame| {
            if split {
                let name = format!("matte.{f:04}.png");
                for channel in &folders {
                    let path = temp.path().join(channel).join(&name);
                    frame.gray_png(&path, channel)?;
                    verify(&path, frame.plane(channel)?)?;
                }
                return Ok(());
            }
            let dest = temp.path().join(format!("matte.{f:04}.{}", self.format));
            match (self.format.as_str(), &self.channel) {
                ("exr", c) => {
                    frame.export_exr(&dest, c.as_deref(), self.exr_float, self.verify, layout)
                }
                _ => {
                    let c = self.channel.as_deref().unwrap_or("alpha");
                    frame.png(&dest, c)?;
                    verify(&dest, frame.plane(c)?)
                }
            }
        };
        let mut checked = Vec::new();
        if self.check_temporal {
            ensure!(
                last - first >= 2,
                "temporal checks require at least three frames"
            );
            checked.push(self.channel.clone().unwrap_or_else(alpha));
            if (self.format == "exr" || split) && self.channel.is_none() {
                checked.extend(p.channels());
            }
            // Scan the actual pre-encode samples in order. Each matte keeps
            // only a rolling history and the renderer still parallelizes rows.
            let mut scans: Vec<_> = checked
                .iter()
                .map(|_| crate::temporal::Scan::default())
                .collect();
            for f in first..=last {
                let frame = render::render(&p, f as f64, self.samples, self.shutter)?;
                for (scan, name) in scans.iter_mut().zip(&checked) {
                    scan.push(f, p.width as usize, frame.plane(name)?);
                    scan.check(name, f == last)?;
                }
                encode(f, &frame)?;
            }
        } else {
            // Keep the frame fan-out bounded even on very wide machines.
            let bytes = p.width as usize * p.height as usize * (32 + 12 * p.channels().len());
            let batch = (1024 * 1024 * 1024 / bytes).clamp(1, rayon::current_num_threads().min(8));
            for start in (first..=last).step_by(batch) {
                (start..=(start + batch as i32 - 1).min(last))
                    .into_par_iter()
                    .try_for_each(|f| {
                        encode(
                            f,
                            &render::render(&p, f as f64, self.samples, self.shutter)?,
                        )
                    })?
            }
        }
        let verified_files = if self.verify {
            (last - first + 1) as usize * folders.len().max(1)
        } else {
            0
        };
        if let Some(reason) = self.review_reason {
            fs::write(
                temp.path().join("review.json"),
                serde_json::to_vec_pretty(&json!({
                    "first":first,"last":last,"revision":p.revision,"channel":self.channel,
                    "samples":self.samples,"shutter":self.shutter,"verified_files":verified_files,
                    "reason":reason,"check_temporal":false
                }))?,
            )?;
        }
        ensure!(!out.exists(), "output appeared during render");
        fs::rename(temp.path(), &out)?;
        let elapsed = start.elapsed().as_secs_f64();
        Ok(
            json!({"revision":p.revision,"output":out,"first":first,"last":last,"frames":last-first+1,"verified_files":verified_files,"format":self.format,"exr":(self.format=="exr").then(||json!({"origin":layout.origin,"pixel_aspect":layout.pixel_aspect,"float":self.exr_float})),"seconds":elapsed,"temporally_checked":checked,"split_folders":folders,"frames_per_second":(last-first+1) as f64/elapsed}),
        )
    }
}
#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Export {
    project: PathBuf,
    /// Optional named vector split for .mask output.
    #[arg(long)]
    channel: Option<String>,
    /// New .nk (Nuke), .mask (GMask Tracer) or .py (Flame Batch builder).
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 1)]
    #[serde(default = "one")]
    samples: u32,
    #[arg(long, default_value_t = 0.5)]
    #[serde(default = "half")]
    shutter: f64,
}
impl Run for Export {
    fn run(self) -> Result<Value> {
        let p = load(&self.project)?;
        let out = resolve(&self.output)?;
        ensure!(!out.exists(), "choose a new output path");
        fs::create_dir_all(out.parent().context("missing parent")?)?;
        let ext = out.extension().and_then(|s| s.to_str());
        ensure!(
            self.channel.is_none() || ext == Some("mask"),
            "--channel is for .mask exports"
        );
        match ext {
            Some("mask") => {
                ensure!(
                    self.samples == 1,
                    "configure GMask Tracer motion blur in Flame"
                );
                let report = crate::gmask::export(&p, &out, self.channel.as_deref())?;
                return Ok(json!({"revision":p.revision,"output":out,"gmask":report}));
            }
            Some("nk") => {
                ensure!(
                    self.samples == 1,
                    "configure Nuke motion blur inside the host"
                );
                hosts::nuke(&p, &out)?
            }
            Some("py") => {
                let report = hosts::flame(&p, &out, self.samples, self.shutter)?;
                return Ok(json!({"revision":p.revision,"output":out,"flame":report}));
            }
            _ => bail!("output must end in .nk, .mask or .py"),
        }
        Ok(json!({"revision":p.revision,"output":out}))
    }
}
#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Qc {
    /// Check local alpha reversals against independently measured plate motion.
    #[arg(long)]
    #[serde(default)]
    motion_aware: bool,
    /// New directory for motion-aware repairs of this channel as grayscale PNG16.
    /// Implies motion-aware. Leaves the source and project untouched.
    #[arg(long)]
    repair_output: Option<PathBuf>,
    /// Limit per-pixel changes in linear alpha (0..1, default 0.2).
    #[arg(long)]
    max_correction: Option<f32>,
    /// Allow supported detail recovery across 50% alpha near coherent pulses.
    #[arg(long)]
    #[serde(default)]
    recover_detail: bool,
    project: PathBuf,
    #[arg(long)]
    first: Option<i32>,
    #[arg(long)]
    last: Option<i32>,
    #[arg(long, default_value = "alpha")]
    #[serde(default = "alpha")]
    channel: String,
    #[arg(long, default_value_t = 1)]
    #[serde(default = "one")]
    samples: u32,
    #[arg(long, default_value_t = 0.5)]
    #[serde(default = "half")]
    shutter: f64,
}
impl Run for Qc {
    fn run(self) -> Result<Value> {
        let p = load(&self.project)?;
        let first = self.first.unwrap_or(p.first);
        let last = self.last.unwrap_or(p.last);
        p.range(first, last)?;
        let mut motion = if self.motion_aware || self.repair_output.is_some() {
            Some(crate::motion_qc::Review::new(
                &p,
                first,
                last,
                self.repair_output.as_deref(),
                self.max_correction,
                self.recover_detail,
            )?)
        } else {
            ensure!(
                self.max_correction.is_none() && !self.recover_detail,
                "max_correction and recover_detail require motion_aware or repair_output"
            );
            None
        };
        let mut scan = crate::temporal::Scan::default();
        let mut min = f64::INFINITY;
        let mut max = 0f64;
        for f in first..=last {
            let plate = p.source.as_ref().map(|_| media::plate(&p, f)).transpose()?;
            let r = render::render(&p, f as f64, self.samples, self.shutter)?;
            let area = scan.push(f, p.width as usize, r.plane(&self.channel)?);
            if let Some(review) = &mut motion {
                review.push(
                    f,
                    plate.context("motion review requires a plate")?,
                    r.plane(&self.channel)?,
                    area,
                    scan.peak(),
                )?;
            }
            min = min.min(area);
            max = max.max(area);
        }
        let mut report = scan.finish();
        report["revision"] = json!(p.revision);
        report["first"] = json!(first);
        report["last"] = json!(last);
        report["channel"] = json!(self.channel);
        report["range_pixels"] = json!([min, max]);
        if let Some(review) = motion {
            report["motion"] = review.finish()?;
        }
        Ok(report)
    }
}
#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[group(id = "HelperSettings")]
pub struct Assist {
    pub project: PathBuf,
    #[arg(long)]
    pub(crate) revision: u64,
    /// Registered helper name, e.g. sam3 or corridorkey2.
    #[arg(long)]
    pub helper: String,
    #[arg(long)]
    pub id: String,
    #[arg(long, default_value = "main")]
    #[serde(default = "main_channel")]
    pub channel: String,
    /// JSON object, e.g. {"text":"red bicycle"} or {"box":[10,20,80,150]}.
    #[arg(skip)]
    #[serde(default)]
    pub options: Value,
}
fn main_channel() -> String {
    "main".into()
}
impl Run for Assist {
    fn run(self) -> Result<Value> {
        let mut p = store::load(&self.project)?;
        check(&p, self.revision)?;
        let dir = helpers::assist(&mut p, &self)?;
        save(&self.project, &mut p, false)?;
        let _ = dir.keep();
        Ok(summary(&p))
    }
}
#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Guide {
    /// workflow, color, grading, grade-beauty, resolve, shot-planning, practice, tracking, matte-qc, solve, evidence, review-gif, fusion, refinement, surface or tools
    section: Option<String>,
}
impl Run for Guide {
    fn run(self) -> Result<Value> {
        let section = self.section.as_deref().unwrap_or("workflow");
        let text = match section {
            "resolve" => include_str!("../docs/resolve.md"),
            "grade-beauty" => include_str!("../docs/grade-beauty.md"),
            "grading" => include_str!("../docs/grading.md"),
            "color" => include_str!("../docs/color.md"),
            "workflow" => include_str!("../skills/rotoisfun/SKILL.md"),
            "shot-planning" => include_str!("../skills/rotoisfun/references/shot-planning.md"),
            "practice" => include_str!("../skills/rotoisfun/references/roto-practice.md"),
            "tracking" => include_str!("../skills/rotoisfun/references/tracking.md"),
            "matte-qc" => include_str!("../docs/matte-qc.md"),
            "fusion" => include_str!("../docs/fusion.md"),
            "refinement" => include_str!("../docs/refinement.md"),
            "solve" => include_str!("../skills/rotoisfun/references/solve.md"),
            "evidence" => include_str!("../docs/evidence.md"),
            "review-gif" => include_str!("../docs/review-gif.md"),
            "surface" => include_str!("../docs/surface.md"),
            "tools" => include_str!("../skills/rotoisfun/references/tools.md"),
            _ => bail!(
                "choose workflow, color, grading, grade-beauty, resolve, shot-planning, practice, tracking, matte-qc, solve, evidence, review-gif, fusion, refinement, surface or tools"
            ),
        };
        Ok(json!({"section":section,"markdown":text}))
    }
}
