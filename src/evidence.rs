//! Read-only temporal comparison. Both versions sample the same subpixel
//! correspondences from independent, reverse-checked plate patch searches.
use crate::{
    api::Run,
    media,
    model::{Project, V},
    motion::dense,
    render, store,
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use image::RgbImage;
use rayon::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeSet, VecDeque},
    path::PathBuf,
};

mod measure;

fn alpha() -> String {
    "alpha".into()
}
fn one() -> u32 {
    1
}
fn radius() -> u32 {
    24
}
fn numbers<const N: usize>(s: &str) -> Result<[i32; N], String> {
    let bad = || format!("expected {N} comma-separated integers");
    let values = s
        .split(',')
        .map(|x| x.trim().parse::<i32>().map_err(|_| bad()))
        .collect::<Result<Vec<_>, _>>()?;
    values.try_into().map_err(|_| bad())
}

#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Evidence {
    /// Candidate project. Supply reference or compare.
    project: PathBuf,
    /// Reference project with the same linked plate, origin and frame rate.
    #[arg(long)]
    reference: Option<PathBuf>,
    #[arg(long, default_value = "alpha")]
    #[serde(default = "alpha")]
    channel: String,
    /// Before channel, defaults to channel in reference.
    #[arg(long)]
    compare: Option<String>,
    #[arg(long)]
    first: Option<i32>,
    #[arg(long)]
    last: Option<i32>,
    #[arg(long, default_value_t = 1)]
    #[serde(default = "one")]
    samples: u32,
    #[arg(long, default_value_t = 0.)]
    #[serde(default)]
    shutter: f64,
    /// Maximum plate displacement per axis per frame (1..256 pixels).
    #[arg(long, default_value_t = 24)]
    #[serde(default = "radius")]
    search: u32,
    /// First frame after each cut.
    #[arg(long, value_delimiter = ',')]
    #[serde(default)]
    cuts: Vec<i32>,
    /// Inclusive ranges with no visible subject.
    #[arg(long, value_parser=numbers::<2>, value_name="START,END")]
    #[serde(default)]
    absent: Vec<[i32; 2]>,
    /// Up to 128 [frame,x,y] peak origins for 16×16 and 64×64 reviews.
    #[arg(long, value_parser=numbers::<3>, value_name="FRAME,X,Y")]
    #[serde(default)]
    tiles: Vec<[i32; 3]>,
}

impl Run for Evidence {
    fn run(self) -> Result<Value> {
        ensure!(
            self.reference.is_some() || self.compare.is_some(),
            "provide reference or compare"
        );
        let p = store::load(&self.project)?;
        let r = if let Some(path) = &self.reference {
            store::load(path)?
        } else {
            p.clone()
        };
        self.analyze(r, p)
    }
}

struct Frame {
    number: i32,
    plate: RgbImage,
    reduced: Option<RgbImage>,
    planes: Vec<[u16; 2]>,
    step: u32,
}

impl Frame {
    fn new(number: i32, plate: RgbImage, planes: Vec<[u16; 2]>) -> Self {
        let (w, h) = plate.dimensions();
        let step = (((w * h) as f32 / 150_000.).sqrt().ceil() as u32)
            .min(w.min(h) / 32)
            .max(1);
        let reduced = (step > 1).then(|| {
            image::imageops::resize(
                &plate,
                w.div_ceil(step),
                h.div_ceil(step),
                image::imageops::FilterType::Triangle,
            )
        });
        Self {
            number,
            plate,
            reduced,
            planes,
            step,
        }
    }

    fn analysis(&self) -> &RgbImage {
        self.reduced.as_ref().unwrap_or(&self.plate)
    }

    fn values(&self, idx: usize) -> V {
        self.planes[idx].map(|v| v as f32 / 65535.)
    }
}

// Stages projects may have dozens of full-size channels. Avoid decoding
// unrelated PNG sequences when rendering a single named channel.
fn select(p: &mut Project, channel: &str) -> Result<()> {
    if channel != "alpha" {
        p.rasters.retain(|r| r.channel == channel);
        p.shapes.retain(|s| s.channel == channel);
        ensure!(
            !p.rasters.is_empty() || !p.shapes.is_empty(),
            "unknown matte channel {channel:?}"
        );
    }
    Ok(())
}

#[derive(Default)]
struct Report {
    frames: u64,
    changed: u64,
    crossings: u64,
    endpoints: u64,
    absent_samples: u64,
    absent_frames: u64,
    windows: u64,
    unsupported: u64,
    scores: measure::Scores,
    worst: Vec<(u64, i32, Value)>,
    tiles: Vec<Value>,
}

impl Report {
    fn compare_pixels(&mut self, f: &Frame, endpoint: bool, absent: bool) {
        self.frames += 1;
        self.absent_frames += u64::from(absent);
        for &[a, b] in &f.planes {
            self.changed += u64::from(a != b);
            self.crossings += u64::from((a >= 32768) != (b >= 32768));
            self.endpoints += u64::from(endpoint && a != b);
            self.absent_samples += u64::from(absent && b != 0);
        }
    }

    fn add(&mut self, frame: i32, pixels: u64, score: measure::Scores) {
        self.scores.add(&score);
        self.windows += 1;
        self.unsupported += u64::from(score.matched == 0);
        if score.high[1] > 0 {
            self.worst
                .push((score.high[1], frame, score.report(pixels)));
            self.worst
                .sort_by_key(|(count, n, _)| (std::cmp::Reverse(*count), *n));
            self.worst.truncate(8);
        }
    }

    fn finish(self, pixels: u64) -> Value {
        let mut summary = self.scores.report(pixels * self.windows);
        summary["checked_frames"] = json!(self.frames);
        summary["checked_windows"] = json!(self.windows);
        summary["unmatched_windows"] = json!(self.unsupported);
        summary["absent_frames"] = json!(self.absent_frames);
        summary["nonzero_absent_pixels"] = json!(self.absent_samples);
        summary["half_contour_changes"] = json!(self.crossings);
        summary["changed"] = json!(self.changed);
        summary["endpoint_changes"] = json!(self.endpoints);
        let worst = self
            .worst
            .into_iter()
            .map(|(_, n, mut v)| {
                v["frame"] = json!(n);
                v
            })
            .collect::<Vec<_>>();
        json!({"summary":summary,"tiles":self.tiles,"worst_windows":worst,
            "method":"Reverse-checked plate patch flow. Alpha error above 0.20 at joint weight above 0.80. No verdict on unmatched pixels."})
    }
}

impl Evidence {
    fn analyze(&self, mut reference: Project, mut p: Project) -> Result<Value> {
        let first = self.first.unwrap_or(p.first);
        let last = self.last.unwrap_or(p.last);
        let compare = self.compare.as_deref().unwrap_or(&self.channel);
        p.range(first, last)?;
        crate::matte_check::compatible(&p, &reference, first, last)?;
        let src = p
            .source
            .as_deref()
            .context("evidence needs a linked plate")?;
        let old = reference
            .source
            .as_deref()
            .context("reference needs a linked plate")?;
        ensure!(
            reference.first == p.first && (reference.fps - p.fps).abs() < 1e-6,
            "reference and project must have identical timeline origins and frame rates"
        );
        for n in [first, last] {
            ensure!(
                media::pattern(src, n)?.canonicalize()?
                    == media::pattern(old, n)?.canonicalize()?,
                "reference must link the same plate"
            );
        }
        ensure!((1..=256).contains(&self.search), "search must be 1..256");
        ensure!(
            self.tiles.len() <= 128,
            "at most 128 review tiles per request"
        );
        for &[f, x, y] in &self.tiles {
            ensure!(
                (first..=last).contains(&f)
                    && (0..p.width as i32).contains(&x)
                    && (0..p.height as i32).contains(&y),
                "tile origin [{f},{x},{y}] outside review range or plate"
            );
        }
        let mut boundaries = BTreeSet::from([first, last + 1]);
        for &n in &self.cuts {
            ensure!((first..=last).contains(&n), "cut outside review range");
            boundaries.insert(n);
        }
        let mut absent = self.absent.clone();
        absent.sort_unstable();
        let mut prev = first - 1;
        for &[a, b] in &absent {
            ensure!(
                a > prev && a <= b && b <= last,
                "invalid or overlapping absence"
            );
            boundaries.extend([a, b + 1]);
            prev = b;
        }
        select(&mut reference, compare)?;
        select(&mut p, &self.channel)?;
        let mut report = Report::default();
        let pixels = u64::from(p.width) * u64::from(p.height);
        let mut start = first;
        for &end in boundaries.range(first + 1..) {
            // No look-ahead crosses an absence or cut, even on ±2 probes.
            let k = absent.partition_point(|&[_, b]| b < start);
            let hidden = absent.get(k).is_some_and(|&[a, _]| a <= start);
            let distance = if hidden {
                0
            } else if self.tiles.iter().any(|t| (start..end).contains(&t[0])) {
                2
            } else {
                1
            };
            let mut queue = VecDeque::new();
            let mut read = start;
            for n in start..end {
                let origin = (n - distance).max(start);
                if n - start > distance {
                    queue.pop_front();
                }
                while read <= n + distance && read < end {
                    queue.push_back(self.read(&reference, &p, read, compare)?);
                    read += 1;
                }
                let get = |j: i32| &queue[(j - origin) as usize];
                let here = get(n);
                let endpoint = n == start || n == end - 1;
                report.compare_pixels(here, endpoint && !hidden, hidden);
                if !endpoint && !hidden {
                    let score = measure::window(get(n - 1), here, get(n + 1), self.search)?;
                    report.add(n, pixels, score);
                }
                for &t in self.tiles.iter().filter(|t| t[0] == n) {
                    let row = if endpoint || hidden {
                        json!({"frame":n,"tile_origin":[t[1],t[2]],"skipped":if hidden{"absent"}else{"segment_endpoint"}})
                    } else {
                        let others = [n - 1, n + 1, n - 2, n + 2]
                            .into_iter()
                            .filter(|f| (start..end).contains(f))
                            .map(get)
                            .collect::<Vec<_>>();
                        measure::tile(here, &others, t, self.search)?
                    };
                    report.tiles.push(row);
                }
            }
            start = end;
        }
        let mut value = report.finish(pixels);
        value["first"] = json!(first);
        value["last"] = json!(last);
        value["revision"] = json!(p.revision);
        value["reference_revision"] = json!(reference.revision);
        value["channel"] = json!(self.channel);
        value["compare"] = json!(compare);
        Ok(value)
    }

    fn read(&self, reference: &Project, p: &Project, n: i32, compare: &str) -> Result<Frame> {
        let render = |proj: &Project, name: &str| {
            let mut r = render::render(proj, n as f64, self.samples, self.shutter)?;
            if name == "alpha" {
                Ok(r.alpha)
            } else {
                r.channels.remove(name).context("missing channel")
            }
        };
        let before = render(reference, compare)?;
        let after = render(p, &self.channel)?;
        let planes = before
            .into_par_iter()
            .zip(after)
            .map(|(a, b)| [a, b].map(|v| (v * 65535.).round() as u16))
            .collect();
        Ok(Frame::new(n, media::plate(p, n)?, planes))
    }
}

#[cfg(test)]
mod tests;
