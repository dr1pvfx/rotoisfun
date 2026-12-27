//! Lighting from the original shot. The viewer, CLI and MCP share this job.
//! Snapshot the roto once and publish the assessment and lighting together.
use crate::{
    api::{self, Run},
    assess::Assess,
    grade, render, store,
};
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use clap::Args;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

#[derive(Debug, Default, Args, Deserialize, Serialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Hdri {
    /// Saved shot. Reopens original media behind a managed proxy.
    #[arg(long)]
    project: Option<PathBuf>,
    /// Optional expected project revision.
    #[arg(long)]
    revision: Option<u64>,
    /// Single uncut movie, image or sequence (#### or %04d) instead of project.
    #[arg(long)]
    source: Option<PathBuf>,
    /// Ordered still paths instead of source. Repeat --still in capture order.
    #[arg(long = "still")]
    stills: Vec<PathBuf>,
    /// Inclusive project or file numbers. Standalone movies start at zero.
    #[arg(long, allow_negative_numbers = true)]
    first: Option<i32>,
    #[arg(long, allow_negative_numbers = true)]
    last: Option<i32>,
    /// Frame rate for the rotation camera. Defaults to project, source or 24 fps.
    #[arg(long)]
    fps: Option<f64>,
    /// Sample every Nth frame starting at first (default 1).
    #[arg(long)]
    stride: Option<u32>,
    /// Fresh directory. May be omitted for dry runs.
    #[arg(long)]
    output: Option<PathBuf>,
    /// Also scan the entire linked project for roto prep into assessment/.
    #[arg(long)]
    assess: bool,
    /// Saved roto channel to exclude, e.g. alpha or person. Default uses no holdout.
    #[arg(long)]
    holdout: Option<String>,
    /// Optional aligned exclusion image or sequence. White blocks foreground.
    #[arg(long)]
    exclude: Option<PathBuf>,
    /// Plane of the external exclusion (default A or the single plane).
    #[arg(long)]
    exclude_channel: Option<String>,
    /// perspective (default), latlong (2:1) or mirror_ball (tightly cropped sphere).
    #[arg(long)]
    projection: Option<String>,
    /// auto (register overlapping perspective images) or fixed (locked camera).
    #[arg(long)]
    alignment: Option<String>,
    /// Horizontal field of view, 5 to 170 degrees. Defaults to 65 for perspective.
    #[arg(long)]
    fov: Option<f64>,
    /// Focal length in horizontal source pixels instead of fov.
    #[arg(long)]
    focal_px: Option<f64>,
    /// Solved camera JSON for the matching undistorted raster. See guide hdri.
    #[arg(long)]
    camera: Option<PathBuf>,
    /// Matchmove directory with solution.json and lens maps for this original plate.
    #[arg(long)]
    matchmove: Option<PathBuf>,
    /// Wait up to this many seconds (1..3600) for an in-progress matchmove to publish.
    #[arg(long)]
    wait_for_matchmove: Option<u32>,
    /// Camera frame corresponding to first when numbering differs.
    #[arg(long, allow_negative_numbers = true)]
    camera_first: Option<i32>,
    /// Stop offsets per input frame, brighter = positive. CLI e.g. --exposures=-3,0,3
    #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
    exposures: Vec<f64>,
    /// SDR expansion: off (default), prepare (write DiffHDR input) or diffhdr (CUDA). 2K only.
    #[arg(long)]
    sdr_expansion: Option<String>,
    /// Import a matching DiffHDR_Pano result directory instead of running CUDA here.
    #[arg(long)]
    diffhdr_result: Option<PathBuf>,
    /// Manual near-white lift, 0 to 8 stops. Defaults to 0. Unbracketed SDR only.
    #[arg(long)]
    highlight_stops: Option<f64>,
    /// Rotate the environment to the right in degrees.
    #[arg(long, allow_negative_numbers = true)]
    yaw: Option<f64>,
    /// Even output width, 128 to 4096 (default 2048). Height is half.
    #[arg(long)]
    width: Option<u32>,
    /// diffuse (default) estimates unseen light. black leaves gaps unlit.
    #[arg(long)]
    fill: Option<String>,
    /// Source color encoding, e.g. linear, srgb, rec709, ACEScg or a camera log space.
    #[arg(long)]
    input_space: Option<String>,
    /// Built-in OCIO URI or show for the trusted startup config.
    #[arg(long)]
    config: Option<String>,
    /// Confirm a finished Rec.709 SDR image.
    #[arg(long)]
    display_ready: bool,
    /// Validate inputs, color, camera and bracket settings without rendering.
    #[arg(long)]
    dry_run: bool,
}

impl Run for Hdri {
    fn run(self) -> Result<Value> {
        self.with_progress(Arc::default())
    }
}

impl Hdri {
    pub fn with_progress(mut self, progress: Arc<Mutex<String>>) -> Result<Value> {
        *progress.lock().unwrap() = "checking lighting inputs".into();
        ensure!(
            usize::from(self.source.is_some())
                + usize::from(self.project.is_some())
                + usize::from(!self.stills.is_empty())
                == 1,
            "choose one of project, source or stills"
        );
        ensure!(
            self.project.is_some()
                || (!self.assess && self.holdout.is_none() && self.revision.is_none()),
            "assess, holdout and revision require project"
        );
        ensure!(
            self.exclude.is_some() || self.exclude_channel.is_none(),
            "exclude_channel requires exclude"
        );
        // serde_json encodes NaN and infinity as null. Never silently replace
        // a bad CLI calibration with the automatic defaults.
        ensure!(
            [
                self.fps,
                self.fov,
                self.focal_px,
                self.highlight_stops,
                self.yaw
            ]
            .into_iter()
            .flatten()
            .chain(self.exposures.iter().copied())
            .all(f64::is_finite),
            "expected finite lighting and camera settings"
        );
        ensure!(
            self.dry_run || self.output.is_some(),
            "supply a fresh HDRI output directory"
        );
        if let Some(out) = &mut self.output {
            *out = store::resolve(out)?;
            ensure!(
                !out.try_exists()? && !out.is_symlink(),
                "choose a new HDRI output directory"
            );
        }

        let project = self.project.as_deref().map(store::load).transpose()?;
        let mut req = serde_json::to_value(&self)?;
        if let Some(p) = &project {
            if let Some(revision) = self.revision {
                api::check(p, revision)?;
            }
            let source = p
                .source
                .as_deref()
                .context("project needs a linked plate")?;
            let first = self.first.unwrap_or(p.first);
            let last = self.last.unwrap_or(p.last);
            p.range(first, last)?;
            if let Some(ch) = &self.holdout {
                ensure!(
                    ch == "alpha" || p.channels().contains(ch),
                    "unknown holdout channel {ch}"
                );
            }
            req["fps"] = json!(self.fps.unwrap_or(p.fps));
            req["first"] = json!(first);
            req["last"] = json!(last);
            req["source"] = json!(source);
            req["roto"] = json!({"width":p.width, "height":p.height, "project_first":p.first,
                "revision":p.revision, "manifest": store::plate_manifest(Some(source))});
        }

        let private = tempfile::tempdir()?;
        for (name, code) in [
            ("hdri.py", include_str!("../helpers/hdri.py")),
            (
                "hdri_diffhdr.py",
                include_str!("../helpers/hdri_diffhdr.py"),
            ),
            ("hdri_review.py", include_str!("../helpers/hdri_review.py")),
            ("hdri_source.py", include_str!("../helpers/hdri_source.py")),
            ("hdri_camera.py", include_str!("../helpers/hdri_camera.py")),
            ("hdri_track.py", include_str!("../helpers/hdri_track.py")),
            (
                "hdri_projection.py",
                include_str!("../helpers/hdri_projection.py"),
            ),
        ] {
            fs::write(private.path().join(name), code)?;
        }
        let cmd = grade::runtime(private.path(), "hdri.py")?;
        if self.dry_run {
            return grade::run_worker(cmd, &req, progress, "HDRI");
        }

        let out = self.output.as_deref().unwrap();
        let parent = out.parent().context("missing output parent")?;
        fs::create_dir_all(parent)?;
        let stage = tempfile::Builder::new()
            .prefix(".hdri-")
            .tempdir_in(parent)?;
        req["stage"] = json!(stage.path());
        let mut result = std::thread::scope(|scope| -> Result<Value> {
            let assessment = project
                .as_ref()
                .filter(|_| self.assess)
                .map(|p| scope.spawn(|| Assess::scan(p, &[], &stage.path().join("assessment"))));
            if let (Some(p), Some(ch)) = (&project, &self.holdout) {
                let first = self.first.unwrap_or(p.first);
                let last = self.last.unwrap_or(p.last);
                let stride = self.stride.unwrap_or(1);
                ensure!(stride > 0, "stride must be positive");
                for f in (first..=last).step_by(stride as usize) {
                    *progress.lock().unwrap() = format!("rendering holdout {f} of {last}");
                    let matte = render::render(p, f.into(), 2, 0.)?;
                    matte.gray_png(&private.path().join(format!("holdout-{f}.png")), ch)?;
                }
            }
            let mut result = grade::run_worker(cmd, &req, progress.clone(), "HDRI")?;
            if let Some(handle) = assessment {
                *progress.lock().unwrap() = "finishing roto assessment".into();
                let mut scan = handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("assessment worker failed"))??;
                scan["assessment"] = json!(out.join("assessment"));
                result["roto_assessment"] = scan;
            }
            Ok(result)
        })?;
        result["output"] = json!(out);
        fs::write(
            stage.path().join("report.json"),
            serde_json::to_vec_pretty(&result)?,
        )?;
        ensure!(
            !out.try_exists()? && !out.is_symlink(),
            "choose a new HDRI output directory"
        );
        fs::rename(stage.path(), out)?;
        Ok(result)
    }
}

/// A browser session may adjust lighting settings but never supply any paths.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ViewerRequest {
    revision: u64,
    first: i32,
    last: i32,
    width: u32,
    projection: String,
    alignment: String,
    fov: Option<f64>,
    holdout: Option<String>,
    fill: String,
    #[serde(default)]
    assess: bool,
    sdr_expansion: Option<String>,
    highlight_stops: Option<f64>,
    #[serde(default)]
    exposures: Vec<f64>,
}

pub fn from_viewer(
    path: &Path,
    body: &[u8],
    matchmove: Option<&Path>,
    camera_first: Option<i32>,
) -> Result<Value> {
    let v: ViewerRequest = serde_json::from_slice(body)?;
    let solved = v.alignment == "matchmove";
    let (directory, offset) = if solved {
        let directory = matchmove.context("start serve with --matchmove for solved cameras")?;
        let offset = if let Some(start) = camera_first {
            let p = store::load(path)?;
            api::check(&p, v.revision)?;
            p.range(v.first, v.last)?;
            Some(
                start
                    .checked_add(v.first - p.first)
                    .context("invalid camera offset")?,
            )
        } else {
            None
        };
        (Some(directory.to_owned()), offset)
    } else {
        (None, None)
    };
    let output = path.with_extension(format!("hdri-{}", uuid::Uuid::new_v4().simple()));
    let mut report = Hdri {
        project: Some(path.to_owned()),
        output: Some(output.clone()),
        revision: Some(v.revision),
        first: Some(v.first),
        last: Some(v.last),
        width: Some(v.width),
        projection: Some(v.projection),
        alignment: (!solved).then_some(v.alignment),
        matchmove: directory,
        camera_first: offset,
        fov: v.fov,
        holdout: v.holdout,
        fill: Some(v.fill),
        exposures: v.exposures,
        sdr_expansion: v.sdr_expansion,
        highlight_stops: v.highlight_stops,
        assess: v.assess,
        ..Default::default()
    }
    .run()?;
    for name in ["preview", "coverage", "lighting", "expansion"] {
        if name == "expansion" && report.get("expansion_mask").is_none() {
            continue;
        }
        let png = fs::read(output.join(format!("{name}.png")))?;
        report[format!("{name}_data")] =
            json!(format!("data:image/png;base64,{}", STANDARD.encode(png)));
    }
    Ok(report)
}
