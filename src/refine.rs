//! Non-destructive shot pipeline. Stage boundaries are baked so a new pass
//! can start from any saved intermediate, even on a machine without models.
mod band;
mod inference;
mod overlay;
mod polish;
mod solve;
mod stabilize;
mod timeline;
pub use solve::{Settings, Solve};

use crate::{
    api::Run,
    fusion, helpers, media,
    model::{Mode, Project, Raster},
    motion::TrackPass,
    render, store,
};
use anyhow::{Context, Result, ensure};
use band::Band;
use clap::Args;
use inference::Helper;
use polish::{Cleanup, Finish, Smooth};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use stabilize::Stabilize;
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[group(id = "RefinementSettings")]
pub struct Refine {
    project: PathBuf,
    /// Input channel, or new channel for the recipe's selector helper.
    #[arg(long)]
    base: String,
    /// New directory for review stages, final matte and projects.
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    first: Option<i32>,
    #[arg(long)]
    last: Option<i32>,
    /// Optional source revision guard.
    #[arg(long)]
    revision: Option<u64>,
    /// Ordered passes. See guide refinement for examples.
    #[arg(skip)]
    #[serde(default)]
    pub recipe: Recipe,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Recipe {
    /// Strict in-memory spline tracks. A lost track aborts the job.
    tracks: Vec<TrackPass>,
    /// Optional registered helper to generate the selector from the plate.
    selector: Option<Helper>,
    cleanup: Cleanup,
    /// Ordered passes. Only the first can be raw, hard or guided.
    passes: Vec<Pass>,
    finish: Finish,
    /// Full finish snapshots. Interpolate from finish at the start and hold the last key.
    finish_keys: Vec<polish::FinishKey>,
    /// Omit for no temporal processing. An empty object enables symmetric mode.
    stabilize: Option<Stabilize>,
    /// Also classify final alpha reversals against the plate within visible segments.
    motion_aware: bool,
    /// First frame after each cut. Resets model and temporal history.
    cuts: BTreeSet<i32>,
    /// Frames that keep the finished alpha untouched by stabilization.
    pins: BTreeSet<i32>,
    /// Inclusive ranges with no visible subject, including after compositing.
    absent: Vec<[i32; 2]>,
    /// Artist corrections are applied in this order after stabilization.
    composite: Vec<Composite>,
    samples: u32,
    shutter: f64,
}

impl Default for Recipe {
    fn default() -> Self {
        Self {
            tracks: vec![],
            selector: None,
            cleanup: Cleanup::default(),
            passes: vec![Pass::Guided {
                smooth: Smooth::default(),
            }],
            finish: Finish::default(),
            finish_keys: vec![],
            stabilize: None,
            motion_aware: false,
            cuts: BTreeSet::new(),
            pins: BTreeSet::new(),
            absent: vec![],
            composite: vec![],
            samples: 1,
            shutter: 0.5,
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
enum Pass {
    Raw,
    Hard,
    Guided {
        #[serde(default)]
        smooth: Smooth,
    },
    /// Inspect a guide and optional plate overlay without running a model.
    Trimap {
        #[serde(default)]
        band: Band,
    },
    Native {
        #[serde(default)]
        band: Band,
        #[serde(default)]
        smooth: Smooth,
    },
    Detail {
        channel: String,
        #[serde(default)]
        band: Band,
    },
    /// Run an independent plate helper (e.g. RVM) without a trimap. Save the
    /// unblended estimate so confidence windows can be retuned offline.
    Estimate {
        inference: Helper,
        #[serde(default)]
        band: Band,
    },
    Model {
        inference: Helper,
        #[serde(default)]
        band: Band,
    },
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Composite {
    channel: String,
    op: Op,
}
#[derive(Debug, Clone, Copy, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Op {
    Add,
    Subtract,
    Intersect,
    Multiply,
    Holdout,
}

impl Op {
    fn combine(self, a: f32, b: f32) -> f32 {
        match self {
            Self::Add => a.max(b),
            Self::Subtract => (a - b).max(0.),
            Self::Intersect => a.min(b),
            Self::Multiply => a * b,
            Self::Holdout => a * (1. - b),
        }
    }
}

struct Job<'a> {
    p: &'a Project,
    recipe: &'a Recipe,
    first: i32,
    last: i32,
    dir: &'a Path,
}
fn select(p: &Project, names: &[&str]) -> Project {
    let mut q = p.clone();
    q.shapes
        .retain(|s| s.enabled && names.contains(&s.channel.as_str()));
    q.rasters
        .retain(|r| r.enabled && names.contains(&r.channel.as_str()));
    q
}

impl Job<'_> {
    fn layers(&self, p: &Project, f: i32) -> Result<render::Frame> {
        render::render(p, f as f64, self.recipe.samples, self.recipe.shutter)
    }
    fn section(&self, name: &str) -> Result<()> {
        fs::create_dir(self.dir.join(name))?;
        Ok(())
    }
    fn path(&self, name: &str, f: i32) -> PathBuf {
        self.dir.join(name).join(format!("matte.{f:04}.png"))
    }
    fn write(&self, name: &str, f: i32, a: &[f32]) -> Result<()> {
        render::gray_png(&self.path(name, f), self.p.width, self.p.height, a)
    }
    fn raster(&self, name: &str, relative: bool) -> Raster {
        let path = Path::new(name).join("matte.####.png");
        Raster {
            id: name.into(),
            channel: name.into(),
            enabled: true,
            mode: Mode::Add,
            first: self.first,
            last: self.last,
            component: "luma".into(),
            source: if relative { path } else { self.dir.join(path) }
                .to_string_lossy()
                .into_owned(),
        }
    }
    fn read(&self, name: &str, f: i32) -> Result<Vec<f32>> {
        media::mask(self.p, &self.raster(name, false), f)
    }
    fn absent(&self, f: i32) -> bool {
        let intervals = &self.recipe.absent;
        intervals
            .get(intervals.partition_point(|&[_, b]| b < f))
            .is_some_and(|&[a, _]| a <= f)
    }
    fn check(&self, base: &str) -> Result<()> {
        let recipe = self.recipe;
        ensure!(self.p.source.is_some(), "refine needs a linked plate");
        ensure!(
            (1..=256).contains(&recipe.samples)
                && recipe.shutter.is_finite()
                && recipe.shutter >= 0.,
            "invalid exposure"
        );
        ensure!(
            (1..=16).contains(&recipe.passes.len()),
            "use 1..16 refinement passes"
        );
        recipe.cleanup.validate()?;
        recipe.finish.validate()?;
        polish::FinishKey::check(&recipe.finish_keys, self.first, self.last)?;
        if let Some(s) = &recipe.stabilize {
            s.validate()?;
        }
        ensure!(
            !recipe.motion_aware || self.p.width.min(self.p.height) >= 24,
            "motion-aware review requires a plate at least 24x24"
        );
        ensure!(
            recipe
                .cuts
                .iter()
                .all(|f| *f > self.first && *f <= self.last),
            "cuts must begin inside the range after its first frame"
        );
        let mut last = self.first - 1;
        for &[a, b] in &recipe.absent {
            ensure!(
                a > last && b >= a && b <= self.last,
                "use ordered, non-overlapping absent intervals inside the range"
            );
            last = b;
        }
        ensure!(
            recipe
                .pins
                .iter()
                .all(|f| *f >= self.first && *f <= self.last && !self.absent(*f)),
            "pin outside visible range"
        );
        let catalog = helpers::list();
        let mut names = recipe
            .cleanup
            .region
            .as_deref()
            .into_iter()
            .collect::<Vec<_>>();
        if let Some(selector) = &recipe.selector {
            ensure!(
                !self.p.channels().iter().any(|name| name == base),
                "selector requires a new base channel"
            );
            let mut probe = self.p.clone();
            probe.rasters.push(Raster {
                id: base.into(),
                channel: base.into(),
                ..self.raster("selector", false)
            });
            probe.validate()?;
            selector.validate(self, &catalog, false)?;
            if let Some(seed) = &selector.seed {
                names.push(seed.as_str());
            }
        } else {
            names.push(base);
        }
        for (i, pass) in recipe.passes.iter().enumerate() {
            match pass {
                Pass::Guided { smooth } => smooth.validate()?,
                Pass::Native { smooth, .. } => smooth.validate()?,
                Pass::Model { inference, .. } => inference.validate(self, &catalog, true)?,
                Pass::Estimate { inference, .. } => {
                    inference.validate(self, &catalog, false)?;
                    if let Some(seed) = &inference.seed {
                        names.push(seed);
                    }
                }
                Pass::Detail { channel, .. } => names.push(channel),
                _ => {}
            }
            if let Some(band) = pass.band() {
                band.check()?;
                names.extend(band.channels());
            } else {
                ensure!(i == 0, "raw, hard and guided are first-pass choices");
            }
        }
        names.extend(recipe.composite.iter().map(|c| c.channel.as_str()));
        for name in names {
            ensure!(
                self.p
                    .rasters
                    .iter()
                    .any(|r| r.channel == name && r.enabled)
                    || self.p.shapes.iter().any(|s| s.channel == name && s.enabled),
                "expected an enabled source channel, got {name:?}"
            );
        }
        Ok(())
    }

    fn prepare(&self, base: &str, stages: &mut Vec<String>, log: &mut impl Write) -> Result<Value> {
        for name in ["selector", "raw", "hard", "prepared"] {
            self.section(name)?;
            stages.push(name.to_owned());
        }
        if let Some(helper) = &self.recipe.selector {
            helper.run(self, "selector", None)?;
        }
        let source = select(self.p, &[base]);
        let region = self
            .recipe
            .cleanup
            .region
            .as_deref()
            .map(|name| select(self.p, &[name]));
        let mut missing = vec![];
        let mut missing_count = 0usize;
        for f in self.first..=self.last {
            let mut alpha = if self.recipe.selector.is_some() {
                self.read("selector", f)?
            } else {
                self.layers(&source, f)?.alpha
            };
            if self.absent(f) {
                alpha.fill(0.);
            }
            if self.recipe.selector.is_none() || self.absent(f) {
                self.write("selector", f, &alpha)?;
            }
            let empty = alpha.iter().all(|&a| a == 0.);
            if empty && !self.absent(f) {
                missing_count += 1;
                if missing.len() < 32 {
                    missing.push(f);
                }
            }
            writeln!(
                log,
                "{}",
                json!({"stage":"selector","frame":f,"empty":empty,"absent":self.absent(f)})
            )?;
            let (mut soft, mut hard) =
                self.recipe
                    .cleanup
                    .run(&alpha, self.p.width as usize, self.p.height as usize);
            // Compute topology on the full frame. Applying a window before
            // connected-component analysis would create false border holes.
            if let Some(window) = &region {
                let area = self.layers(window, f)?.alpha;
                for ((b, &a), w) in hard.iter_mut().zip(&soft).zip(area) {
                    if w < 0.5 {
                        *b = if a > 0. && a >= self.recipe.cleanup.threshold {
                            1.
                        } else {
                            0.
                        };
                    }
                }
            }
            self.write("raw", f, &soft)?;
            self.write("hard", f, &hard)?;
            // Preserve fractional observations everywhere binary cleanup did
            // not intentionally change membership.
            for (a, &b) in soft.iter_mut().zip(&hard) {
                if (*a > 0. && *a >= self.recipe.cleanup.threshold) != (b > 0.5) {
                    *a = b;
                }
            }
            self.write("prepared", f, &soft)?;
        }
        Ok(json!({"unexpected_empty":missing_count,"first_empty":missing}))
    }

    fn project(&self, path: &str, names: &[String]) -> Result<()> {
        // Preserve the movie's original frame zero even with --first.
        let p = Project {
            version: 1,
            revision: 0,
            first: self.p.first,
            last: self.last,
            width: self.p.width,
            height: self.p.height,
            fps: self.p.fps,
            brief: self.p.brief.clone(),
            source: self.p.source.clone(),
            shapes: vec![],
            rasters: names.iter().map(|n| self.raster(n, true)).collect(),
        };
        p.validate()?;
        fs::write(self.dir.join(path), serde_json::to_vec_pretty(&p)?)?;
        Ok(())
    }
}

impl Run for Refine {
    fn run(self) -> Result<Value> {
        self.bake(None)
    }
}
impl Refine {
    fn bake(mut self, solve: Option<solve::Review>) -> Result<Value> {
        let start = Instant::now();
        let mut p = store::load(&self.project)?;
        if let Some(rev) = self.revision {
            crate::api::check(&p, rev)?;
        }
        let first = self.first.unwrap_or(p.first);
        let last = self.last.unwrap_or(p.last);
        p.range(first, last)?;
        let output = store::resolve(&self.output)?;
        ensure!(
            !output.try_exists()? && !output.is_symlink(),
            "choose a new refinement directory"
        );
        let parent = output.parent().context("missing output parent")?;
        fs::create_dir_all(parent)?;
        let tmp = tempfile::Builder::new()
            .prefix(".refine-")
            .tempdir_in(parent)?;
        let dir = tmp.path();
        let tracks = std::mem::take(&mut self.recipe.tracks);
        Job {
            p: &p,
            first,
            last,
            recipe: &self.recipe,
            dir,
        }
        .check(&self.base)?;
        let mut tracking = vec![];
        if let Some(s) = &solve {
            s.stage("tracking splines");
        }
        let mut stops = self.recipe.cuts.clone();
        for [start, end] in &self.recipe.absent {
            stops.insert(*start);
            stops.insert(end + 1);
        }
        for step in tracks {
            tracking.push(step.run(&mut p, first, last, &stops, &self.recipe.absent)?);
        }
        p.validate()?;
        let job = Job {
            p: &p,
            first,
            last,
            recipe: &self.recipe,
            dir,
        };
        let mut tracked = p.clone();
        if self.recipe.selector.is_some() {
            tracked.rasters.push(Raster {
                id: self.base.clone(),
                channel: self.base.clone(),
                ..job.raster("selector", true)
            });
        }
        tracked.revision = 0;
        tracked.validate()?;
        fs::write(
            dir.join("tracked.roto"),
            serde_json::to_vec_pretty(&tracked)?,
        )?;
        let mut stages = vec![];
        let mut log = BufWriter::new(File::create(dir.join("frames.jsonl"))?);
        if let Some(s) = &solve {
            s.stage("selecting subject and preparing alpha");
        }
        let selection = job.prepare(&self.base, &mut stages, &mut log)?;
        let mut input = "prepared".to_owned();
        let mut passes = vec![];
        for (i, pass) in self.recipe.passes.iter().enumerate() {
            let name = format!("pass{:02}", i + 1);
            if let Some(s) = &solve {
                let label = match pass {
                    Pass::Model { .. } => "trimap inference",
                    Pass::Estimate { .. } => "independent inference",
                    _ => "local alpha",
                };
                s.stage(format!("{name} · {label}"));
            }
            let report = pass
                .run(&job, &input, &name, &mut stages, &mut log)
                .with_context(|| format!("refinement pass {}", i + 1))?;
            passes.push(report);
            stages.push(name.clone());
            input = name;
        }
        if let Some(s) = &solve {
            s.stage("finishing and checking temporal stability");
        }
        let stats = job.finish(
            &input,
            &mut stages,
            &mut log,
            solve.as_ref().is_some_and(|s| s.repair),
        )?;
        log.flush()?;
        drop(log);
        job.project("stages.roto", &stages)?;
        job.project("refined.roto", &["final".into()])?;
        let mut report = json!({
            "project":output.join("refined.roto"),"stages_project":output.join("stages.roto"),
            "tracked":output.join("tracked.roto"),"source":output.join("final/matte.####.png"),
            "component":"luma","revision":p.revision,"base":self.base,
            "first":first,"last":last,"frames":last-first+1,"stages":stages,"tracking":tracking,
            "selector":self.recipe.selector.as_ref().map(|h|&h.helper),"selection":selection,
            "cleanup":self.recipe.cleanup,"passes":passes,"finish":self.recipe.finish,
            "finish_keys":self.recipe.finish_keys,
            "stabilize":self.recipe.stabilize,"motion_aware":self.recipe.motion_aware,
            "cuts":self.recipe.cuts,"pins":self.recipe.pins,
            "absent":self.recipe.absent,"composite":self.recipe.composite,"review":stats,
            "samples":self.recipe.samples,"shutter":self.recipe.shutter,
            "frame_log":output.join("frames.jsonl"),"elapsed_ms":start.elapsed().as_millis()
        });
        if let Some(review) = solve {
            report["solve"] = review.run(&job, &output, &report)?;
            report["elapsed_ms"] = json!(start.elapsed().as_millis());
        }
        fs::write(dir.join("report.json"), serde_json::to_vec_pretty(&report)?)?;
        ensure!(
            !output.try_exists()? && !output.is_symlink(),
            "refinement directory already exists"
        );
        fs::rename(dir, &output)?;
        Ok(report)
    }
}
