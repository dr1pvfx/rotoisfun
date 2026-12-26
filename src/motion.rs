//! Shared MCP / CLI entry points. Each solve owns its tracking state, even
//! when multiple projects are open on the same stdio server.
pub(crate) mod dense;
mod fit;
pub(crate) mod flow;
mod prior;
mod spline;

use crate::{
    api::{Run, check},
    media::{self, ReverseFrames},
    model::{Project, V},
    store::{load, save},
    track,
};
use anyhow::{Result, ensure};
use clap::{Args, ValueEnum};
use image::RgbImage;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{path::PathBuf, time::Instant};

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Deserialize, Serialize, JsonSchema,
)]
#[serde(rename_all = "lowercase")]
enum Method {
    #[default]
    Translation,
    Similarity,
    Affine,
    Planar,
    Auto,
    Flow,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Default, ValueEnum, Deserialize, Serialize, JsonSchema,
)]
#[serde(rename_all = "lowercase")]
enum Backend {
    #[default]
    Lk,
    Patch,
}

pub fn list() -> Value {
    json!({
        "native": true, "requires_weights":false,
        "methods":{
            "translation":"Default for compatibility. Single patch, normalized cross-correlation, position only.",
            "similarity":"Move, rotate and scale a rigid piece uniformly.",
            "affine":"Allow independent axis scales and shear.",
            "planar":"Perspective homography for one textured plane, e.g. a sign, screen or road.",
            "auto":"Prefer the simplest well-supported rigid, affine or projective solve.",
            "flow":"Local deformation at individual anchors with a robust shared motion estimate."
        },
        "backends":{
            "lk":"Default. Sparse pyramidal Lucas-Kanade, grid-distributed Shi-Tomasi corners, forward/backward validation.",
            "patch":"Overlapping patch search and subpixel refinement around requested points, forward/backward validation."
        },
        "controls":{
            "track_points":"Read-only. Input points in plate pixels, null after loss. Up to 256 points and 8192 point samples.",
            "track":"Use method auto for an initial solve. Methods other than translation support backend, also, region, exclude, features, tolerance and bidirectional.",
            "safety":"dry_run previews without saving. Add preview_frame for an overlay image. strict withholds partial tracks on loss. For two-way solves, max_disagreement bounds separation in pixels. Existing keys always win.",
            "coordinates":"Full-size top-left pixels. Each matrix maps the previous frame in processing order to the reported frame.",
            "guide":{"section":"tracking"}
        }
    })
}
fn radius() -> u32 {
    32
}
fn budget() -> usize {
    160
}
fn tolerance() -> f32 {
    2.0
}

#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[group(id = "SplineTracking")]
pub struct Track {
    project: PathBuf,
    #[arg(long)]
    revision: u64,
    /// Primary spline and default feature region.
    #[arg(long)]
    id: String,
    #[arg(long)]
    from: i32,
    #[arg(long)]
    to: i32,
    /// Choose auto, similarity, affine, planar or flow. Omit for legacy translation.
    #[arg(long, value_enum, default_value = "translation")]
    #[serde(default)]
    method: Method,
    /// Optical flow engine for all methods except translation.
    #[arg(long, value_enum, default_value = "lk")]
    #[serde(default)]
    backend: Backend,
    /// Repeat for additional splines on the same surface.
    #[arg(long)]
    #[serde(default)]
    also: Vec<String>,
    /// Independent, animated spline defining where to sample motion.
    #[arg(long)]
    region: Option<String>,
    /// Repeat to exclude animated foreground splines from feature sampling.
    #[arg(long)]
    #[serde(default)]
    exclude: Vec<String>,
    /// Maximum per-axis travel per frame in plate pixels, 1..512 (translation up to 256).
    #[arg(long, default_value_t = 32)]
    #[serde(default = "radius")]
    search: u32,
    /// Maximum samples for model fitting per step, 12..1024.
    #[arg(long, default_value_t = 160)]
    #[serde(default = "budget")]
    features: usize,
    /// Robust inlier threshold in plate pixels, 0.1..16.
    #[arg(long, default_value_t = 2.0)]
    #[serde(default = "tolerance")]
    tolerance: f32,
    /// Solve both directions between existing keys and blend. Requires keyed endpoints.
    #[arg(long)]
    #[serde(default)]
    bidirectional: bool,
    /// Withhold a two-way solve above this maximum point disagreement in pixels.
    #[arg(long)]
    max_disagreement: Option<f32>,
    /// Estimate motion and report diagnostics without changing the file.
    #[arg(long)]
    #[serde(default)]
    dry_run: bool,
    /// Optional dry-run frame for a proposed matte overlay PNG. Must be within the track.
    #[arg(long, requires = "dry_run")]
    pub preview_frame: Option<i32>,
    /// Withhold all keys if tracking stops before reaching the end.
    #[arg(long)]
    #[serde(default)]
    strict: bool,
    /// Return all step diagnostics including matrices for up to 512 intervals.
    #[arg(long)]
    #[serde(default)]
    detail: bool,
}

impl Track {
    fn propagate(&self, p: &mut Project) -> Result<Value> {
        if let Some(limit) = self.max_disagreement {
            ensure!(
                self.bidirectional && limit.is_finite() && limit > 0.,
                "max_disagreement requires bidirectional and a positive pixel limit"
            );
        }
        if self.method == Method::Translation {
            ensure!(
                self.also.is_empty()
                    && self.exclude.is_empty()
                    && self.region.is_none()
                    && self.backend == Backend::Lk
                    && !self.bidirectional
                    && self.features == budget()
                    && self.tolerance == tolerance(),
                "translation only supports one patch. Choose method auto, similarity, affine, planar or flow for optical flow controls"
            );
            track::track(p, &self.id, self.from, self.to, self.search)
        } else {
            spline::run(p, self)
        }
    }

    pub fn solve(self) -> Result<(Value, Option<Vec<u8>>)> {
        let start = Instant::now();
        let mut p = load(&self.project)?;
        check(&p, self.revision)?;
        if let Some(f) = self.preview_frame {
            ensure!(
                self.dry_run && (self.from.min(self.to)..=self.from.max(self.to)).contains(&f),
                "preview_frame requires dry_run and a frame inside the track"
            );
        }
        let mut v = self.propagate(&mut p)?;
        let count = v["written"].as_u64().unwrap_or(0);
        v["proposed"] = json!(count);
        let withheld = !v["stopped"].is_null() && (self.strict || self.bidirectional);
        if self.dry_run || withheld {
            v["written"] = json!(0);
        } else if count > 0 {
            save(&self.project, &mut p, false)?;
        }
        v["withheld"] = json!(withheld);
        v["dry_run"] = json!(self.dry_run);
        v["method"] = json!(self.method);
        v["revision"] = json!(p.revision);
        let mut png = None;
        if let Some(f) = self.preview_frame {
            let reached = v["reached"].as_i64().unwrap_or(self.from as i64) as i32;
            if !withheld && (self.from.min(reached)..=self.from.max(reached)).contains(&f) {
                let (meta, bytes) = media::preview(&p, f, "overlay", "alpha", 1280, 1, 0.)?;
                v["preview"] = meta;
                png = Some(bytes);
            } else {
                v["preview_unavailable"] = json!("track withheld or frame beyond reached range");
            }
        }
        v["elapsed_ms"] = json!(start.elapsed().as_millis());
        Ok((v, png))
    }
}

#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[group(id = "PointSettings")]
pub struct TrackPoints {
    project: PathBuf,
    #[arg(long)]
    from: i32,
    #[arg(long)]
    to: i32,
    /// 1..256 [x,y] seed positions in full-size plate pixels.
    #[arg(skip)]
    pub points: Vec<V>,
    /// Optical flow engine, lk or patch.
    #[arg(long, value_enum, default_value = "lk")]
    #[serde(default)]
    backend: Backend,
    /// Per-axis travel limit in full resolution pixels.
    #[arg(long, default_value_t = 32)]
    #[serde(default = "radius")]
    search: u32,
}

fn validate(p: &Project, from: i32, to: i32, search: u32) -> Result<()> {
    p.range(from.min(to), from.max(to))?;
    ensure!(p.source.is_some(), "tracking requires a plate");
    ensure!(from != to, "tracking requires two different frames");
    ensure!((1..=512).contains(&search), "search must be 1..512 pixels");
    Ok(())
}

// Reuse the current frame and pyramid. Reverse movie access decodes bounded
// chunks in presentation order instead of seeking once per feature or frame.
struct Frames<'a> {
    project: &'a Project,
    reverse: ReverseFrames,
    step: i32,
    to: i32,
    search: u32,
    flow: Option<flow::Flow>,
    previous: Option<RgbImage>,
    current: Option<RgbImage>,
}
impl<'a> Frames<'a> {
    fn new(
        project: &'a Project,
        from: i32,
        to: i32,
        search: u32,
        backend: Backend,
    ) -> Result<Self> {
        let mut frames = Self {
            project,
            reverse: ReverseFrames::default(),
            step: (to - from).signum(),
            to,
            search,
            flow: (backend == Backend::Lk).then(flow::Flow::default),
            previous: None,
            current: None,
        };
        frames.advance(from)?;
        Ok(frames)
    }
    fn advance(&mut self, frame: i32) -> Result<()> {
        let image = if self.step < 0 {
            self.reverse.get(self.project, frame, self.to)?
        } else {
            media::plate(self.project, frame)?
        };
        if let Some(flow) = &mut self.flow {
            flow.advance(&image, self.search)?;
        } else {
            self.previous = self.current.replace(image);
        }
        Ok(())
    }
    fn follow(&mut self, points: &[V]) -> Result<Vec<Option<V>>> {
        if points.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(flow) = &mut self.flow {
            Ok(flow
                .track(points, None, self.search)
                .into_iter()
                .map(|h| h.map(|hit| hit.pos))
                .collect())
        } else {
            dense::track(
                self.previous.as_ref().unwrap(),
                self.current.as_ref().unwrap(),
                points,
                self.search,
            )
        }
    }
}

impl Run for TrackPoints {
    fn run(self) -> Result<Value> {
        let start = Instant::now();
        let p = load(&self.project)?;
        validate(&p, self.from, self.to, self.search)?;
        ensure!(
            (1..=256).contains(&self.points.len())
                && (self.from.abs_diff(self.to) as usize + 1) * self.points.len() <= 8192,
            "provide 1..256 seeds and at most 8192 point samples including the start"
        );
        ensure!(
            self.points
                .iter()
                .all(|&[x, y]| (0.0..p.width as f32).contains(&x)
                    && (0.0..p.height as f32).contains(&y)),
            "seed outside plate"
        );
        let mut frames = Frames::new(&p, self.from, self.to, self.search, self.backend)?;
        let mut f = self.from;
        let mut samples = vec![json!({"frame":f,"points":self.points,"visible":self.points.len()})];
        let mut live: Vec<_> = self.points.into_iter().map(Some).collect();
        let mut lost = vec![None; live.len()];
        while f != self.to && live.iter().any(Option::is_some) {
            f += frames.step;
            frames.advance(f)?;
            let seeds: Vec<_> = live.iter().flatten().copied().collect();
            let mut results = frames.follow(&seeds)?.into_iter();
            for (index, point) in live.iter_mut().enumerate() {
                if point.is_some() {
                    *point = results.next().flatten();
                    if point.is_none() {
                        lost[index] = Some(f);
                    }
                }
            }
            samples.push(json!({"frame":f,"points":live,"visible":live.iter().flatten().count()}));
        }
        Ok(
            json!({"revision":p.revision,"backend":self.backend,"from":self.from,"to":self.to,"reached":f,
            "first_lost":lost,"samples":samples,"elapsed_ms":start.elapsed().as_millis()}),
        )
    }
}

/// Strict, in-memory equivalent of track for staged matte jobs. Never saves
/// into the caller's project and never accepts a partial propagation.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct TrackPass {
    id: String,
    from: i32,
    to: i32,
    #[serde(default = "auto_method")]
    method: Method,
    #[serde(default)]
    backend: Backend,
    #[serde(default)]
    also: Vec<String>,
    region: Option<String>,
    #[serde(default)]
    exclude: Vec<String>,
    #[serde(default = "radius")]
    search: u32,
    #[serde(default = "budget")]
    features: usize,
    #[serde(default = "tolerance")]
    tolerance: f32,
    #[serde(default)]
    bidirectional: bool,
    max_disagreement: Option<f32>,
}
fn auto_method() -> Method {
    Method::Auto
}

impl TrackPass {
    pub(crate) fn run(
        self,
        p: &mut Project,
        first: i32,
        last: i32,
        cuts: &std::collections::BTreeSet<i32>,
        absent: &[[i32; 2]],
    ) -> Result<Value> {
        let lo = self.from.min(self.to);
        let hi = self.from.max(self.to);
        ensure!(
            lo >= first && hi <= last && lo < hi,
            "track outside requested interval or empty"
        );
        ensure!(
            cuts.range(lo + 1..=hi).next().is_none(),
            "track across a cut, split it at the boundary"
        );
        ensure!(
            absent.iter().all(|&[a, b]| b < lo || a > hi),
            "track inside an absent interval"
        );
        let q = Track {
            project: PathBuf::new(),
            revision: p.revision,
            id: self.id,
            from: self.from,
            to: self.to,
            method: self.method,
            backend: self.backend,
            also: self.also,
            region: self.region,
            exclude: self.exclude,
            search: self.search,
            features: self.features,
            tolerance: self.tolerance,
            bidirectional: self.bidirectional,
            max_disagreement: self.max_disagreement,
            strict: true,
            dry_run: false,
            preview_frame: None,
            detail: false,
        };
        let mut v = q.propagate(p)?;
        ensure!(
            v["stopped"].is_null(),
            "tracking failed on {:?}: {}",
            q.id,
            v["stopped"]
        );
        v["method"] = json!(q.method);
        Ok(v)
    }
}
