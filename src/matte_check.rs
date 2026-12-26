//! One render per frame for the whole split stack. Keep numeric summaries,
//! a few representative locations and a bounded temporal scan per channel.
use crate::{
    api::Run, matte_alignment, matte_metrics, media, model::Project, render, store, temporal,
};
use anyhow::{Result, ensure};
use clap::Args;
use rayon::prelude::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::PathBuf, time::Instant};

fn limit() -> usize {
    16
}
fn one() -> u32 {
    1
}
fn half() -> f64 {
    0.5
}

/// A known point on the requested target or a holdout, in full plate pixels.
/// Bounds apply to the mean of an optional square neighborhood.
#[derive(Clone, Debug, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Anchor {
    frame: i32,
    x: u32,
    y: u32,
    min: f32,
    max: f32,
    #[serde(default)]
    radius: u32,
}

pub fn validate_anchors(items: &[Anchor], p: &Project, first: i32, last: i32) -> Result<()> {
    ensure!(items.len() <= 512, "at most 512 anchors");
    for (i, a) in items.iter().enumerate() {
        ensure!(
            (first..=last).contains(&a.frame)
                && a.radius <= 64
                && a.x >= a.radius
                && a.y >= a.radius
                && a.x < p.width.saturating_sub(a.radius)
                && a.y < p.height.saturating_sub(a.radius)
                && 0. <= a.min
                && a.min <= a.max
                && a.max <= 1.,
            "anchor {i} must be in range with its entire patch inside the plate, radius 0..64 and 0 <= min <= max <= 1"
        );
    }
    Ok(())
}

impl Anchor {
    fn check(&self, index: usize, plane: &[f32], w: usize) -> Value {
        let r = self.radius;
        let mut sum = 0.;
        let left = (self.x - r) as usize;
        let side = (2 * r + 1) as usize;
        for y in self.y - r..=self.y + r {
            let start = y as usize * w + left;
            sum += plane[start..start + side]
                .iter()
                .copied()
                .map(f64::from)
                .sum::<f64>();
        }
        let mean = (sum / (side * side) as f64) as f32;
        json!({"index":index, "expected":self,"mean":mean,"passed":(self.min..=self.max).contains(&mean)})
    }
}
// clap must treat a single file as one list, not as repeated anchor flags.
type AnchorList = Vec<Anchor>;
fn anchor_file(path: &str) -> Result<Vec<Anchor>> {
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Check {
    project: PathBuf,
    /// Single split to inspect. Default is combined alpha.
    #[arg(long)]
    channel: Option<String>,
    /// Expected coverage at known points. CLI takes a JSON array file. Checks the requested channel, or union with all.
    #[arg(long, value_parser=anchor_file, value_name="FILE")]
    #[serde(default)]
    anchors: Option<AnchorList>,
    /// Scan alpha and all named splits together.
    #[arg(long)]
    #[serde(default)]
    all: bool,
    #[arg(long)]
    first: Option<i32>,
    #[arg(long)]
    last: Option<i32>,
    /// Largest small island or hole in square pixels, inclusive. Zero disables the small-size classifications.
    #[arg(long, default_value_t = 16)]
    #[serde(default = "limit")]
    small_pixels: usize,
    /// Measure local offsets to strong plate edges. Ambiguous or low contrast edges are skipped.
    #[arg(long)]
    #[serde(default)]
    plate_edges: bool,
    /// Compare to the same frames in this .roto, by channel name unless compare is supplied.
    #[arg(long)]
    reference: Option<PathBuf>,
    /// Second channel in this project or the reference. For example, compare eyes against face.
    #[arg(long)]
    compare: Option<String>,
    /// Check if the sum of these distinct channels reconstructs the selected master. Repeat per part.
    #[arg(long)]
    #[serde(default)]
    parts: Vec<String>,
    /// Include individual measurements. Limited to 256 channel-frames. Automatic for a single frame.
    #[arg(long)]
    #[serde(default)]
    detail: bool,
    /// Short agent report with the first flag and peak values and frames per channel.
    #[arg(long)]
    #[serde(default)]
    compact: bool,
    #[arg(long, default_value_t = 1)]
    #[serde(default = "one")]
    samples: u32,
    #[arg(long, default_value_t = 0.5)]
    #[serde(default = "half")]
    shutter: f64,
}

pub fn compatible(a: &Project, b: &Project, first: i32, last: i32) -> Result<()> {
    ensure!(
        (a.width, a.height) == (b.width, b.height),
        "reference and project must have identical dimensions"
    );
    b.range(first, last)
}

#[derive(Default)]
struct Range {
    min: f64,
    max: f64,
    total: f64,
    count: usize,
    min_frame: i32,
    max_frame: i32,
}
impl Range {
    fn push(&mut self, frame: i32, x: f64) {
        if self.count == 0 || x < self.min {
            self.min = x;
            self.min_frame = frame;
        }
        if self.count == 0 || x > self.max {
            self.max = x;
            self.max_frame = frame;
        }
        self.count += 1;
        self.total += x;
    }
    fn summary(self) -> Value {
        json!({"min":self.min,"max":self.max,"mean":self.total/self.count as f64,
            "min_frame":self.min_frame,"max_frame":self.max_frame,"frames":self.count})
    }
}
#[derive(Default)]
struct Summary {
    ranges: BTreeMap<String, Range>,
    examples: BTreeMap<String, Value>,
}
impl Summary {
    fn push(&mut self, frame: i32, data: &Value) {
        for (key, value) in data.as_object().unwrap() {
            if let Some(number) = value.as_f64() {
                let range = self.ranges.entry(key.clone()).or_default();
                range.push(frame, number);
                if range.max_frame == frame && number > 0. {
                    let field = match key.as_str() {
                        "islands" => "island_samples",
                        "pinholes" => "pinhole_samples",
                        "residue_pixels" => "residue_samples",
                        "border_pixels" => "border_sides",
                        "extra_pixels" => "extra_xy",
                        "excess_pixels" => "excess_xy",
                        "missing_pixels" => "missing_xy",
                        "max_error" | "worst_offset_px" => "worst_xy",
                        _ => continue,
                    };
                    self.examples
                        .insert(key.clone(), json!({"frame":frame,"value":data[field]}));
                }
            }
        }
    }
    fn finish(self) -> Value {
        let stats: BTreeMap<_, _> = self
            .ranges
            .into_iter()
            .map(|(k, r)| (k, r.summary()))
            .collect();
        json!({"metrics":stats,"examples":self.examples})
    }
}

#[derive(Default)]
struct Channel {
    temporal: temporal::Scan,
    spatial: Summary,
    comparison: Summary,
    reconstruction: Summary,
    alignment: Summary,
    detail: Vec<Value>,
}
impl Channel {
    fn finish(self, compact: bool) -> Value {
        let scan = self.temporal.finish();
        if compact {
            let mut out =
                json!({"flag_count":scan["flag_count"],"first_flag":scan["first_flags"][0]});
            for (name, summary, keys) in [
                (
                    "spatial",
                    &self.spatial,
                    &[
                        "pinholes",
                        "islands",
                        "border_pixels",
                        "residue_pixels",
                        "invalid_pixels",
                    ][..],
                ),
                ("alignment", &self.alignment, &["p90_offset_px"][..]),
                (
                    "comparison",
                    &self.comparison,
                    &["extra_pixels", "missing_pixels", "max_error"][..],
                ),
                (
                    "reconstruction",
                    &self.reconstruction,
                    &["above_one_code", "max_error"][..],
                ),
            ] {
                if summary.ranges.is_empty() {
                    continue;
                }
                for &key in keys {
                    out[name][key] = summary
                        .ranges
                        .get(key)
                        .map(|r| json!({"max":r.max,"frame":r.max_frame}))
                        .unwrap_or(Value::Null);
                }
            }
            return out;
        }
        let mut out = json!({"spatial":self.spatial.finish(),"temporal":scan["temporal"],
            "flag_count":scan["flag_count"],"first_flags":scan["first_flags"].as_array().unwrap().iter().take(4).collect::<Vec<_>>()});
        if !self.alignment.ranges.is_empty() {
            out["alignment"] = self.alignment.finish();
        }
        if !self.reconstruction.ranges.is_empty() {
            out["reconstruction"] = self.reconstruction.finish();
        }
        if !self.comparison.ranges.is_empty() {
            out["comparison"] = self.comparison.finish();
        }
        if !self.detail.is_empty() {
            out["frames"] = Value::Array(self.detail);
        }
        out
    }
}

impl Run for Check {
    fn run(self) -> Result<Value> {
        let start = Instant::now();
        ensure!(
            !self.all || (self.channel.is_none() && self.compare.is_none()),
            "choose all or a specific channel pair"
        );
        let p = store::load(&self.project)?;
        if !self.parts.is_empty() {
            let names = p.channels();
            let master = self.channel.as_deref().unwrap_or("alpha");
            let mut used = std::collections::BTreeSet::new();
            ensure!(
                !self.all
                    && self
                        .parts
                        .iter()
                        .all(|n| n != master && names.contains(n) && used.insert(n)),
                "parts must be distinct named channels separate from a single master"
            );
        }
        let first = self.first.unwrap_or(p.first);
        let last = self.last.unwrap_or(p.last);
        p.range(first, last)?;
        ensure!(
            !self.plate_edges || p.source.is_some(),
            "plate_edges requires a plate"
        );
        let reference = self.reference.as_deref().map(store::load).transpose()?;
        if let Some(b) = &reference {
            compatible(&p, b, first, last)?;
        }
        let anchors = self.anchors.as_deref().unwrap_or_default();
        validate_anchors(anchors, &p, first, last)?;
        let mut by_frame = BTreeMap::<i32, Vec<_>>::new();
        for (i, a) in anchors.iter().enumerate() {
            by_frame.entry(a.frame).or_default().push((i, a));
        }
        let mut points = vec![];
        let anchor_channel = self.channel.as_deref().unwrap_or("alpha").to_owned();
        let names = if self.all {
            let mut channels = p.channels();
            channels.push("alpha".to_string());
            channels
        } else {
            vec![self.channel.unwrap_or_else(|| "alpha".to_string())]
        };
        let frames = (last - first + 1) as usize;
        let (w, h) = (p.width as usize, p.height as usize);
        ensure!(!(self.detail && self.compact), "choose compact or detail");
        let detail = self.detail || (frames == 1 && !self.compact);
        ensure!(
            !detail || frames * names.len() <= 256,
            "reduce detail to 256 channel-frames"
        );
        ensure!(
            names.len() <= 128 && names.len() * w * h <= 256 * 1024 * 1024,
            "scan fewer channels at this resolution"
        );
        let mut channels: BTreeMap<_, _> = names
            .into_iter()
            .map(|name| (name, Channel::default()))
            .collect();
        for f in first..=last {
            let plate = self.plate_edges.then(|| media::plate(&p, f)).transpose()?;
            let a = render::render(&p, f as f64, self.samples, self.shutter)?;
            if let Some(items) = by_frame.get(&f) {
                let plane = a.plane(&anchor_channel)?;
                points.extend(items.iter().map(|(i, a)| a.check(*i, plane, w)));
            }
            let b = reference
                .as_ref()
                .map(|p| render::render(p, f as f64, self.samples, self.shutter))
                .transpose()?;
            // Frames stay ordered for the temporal windows. Independent planes
            // share the existing Rayon pool, decoded plate and rendered stack.
            channels
                .par_iter_mut()
                .try_for_each(|(name, channel)| -> Result<()> {
                    let plane = a.plane(name)?;
                    channel.temporal.push(f, w, plane);
                    let spatial = matte_metrics::spatial(plane, w, h, self.small_pixels);
                    channel.spatial.push(f, &spatial);
                    let mut row = Value::Null;
                    if detail {
                        row = json!({"frame":f,"spatial":spatial});
                    }
                    if !self.parts.is_empty() {
                        let parts = self
                            .parts
                            .iter()
                            .map(|name| a.plane(name))
                            .collect::<Result<Vec<_>>>()?;
                        let check = reconstruction(plane, &parts, w);
                        channel.reconstruction.push(f, &check);
                        if detail {
                            row["reconstruction"] = check;
                        }
                    }
                    if let Some(rgb) = &plate {
                        let edge = matte_alignment::measure(plane, rgb);
                        channel.alignment.push(f, &edge);
                        if detail {
                            row["alignment"] = edge;
                        }
                    }
                    if b.is_some() || self.compare.is_some() {
                        let other = b
                            .as_ref()
                            .unwrap_or(&a)
                            .plane(self.compare.as_ref().unwrap_or(name))?;
                        let comparison = matte_metrics::compare(plane, other, w, h);
                        channel.comparison.push(f, &comparison);
                        if detail {
                            row["comparison"] = comparison;
                        }
                    }
                    if detail {
                        channel.detail.push(row);
                    }
                    Ok(())
                })?;
        }
        let failed = points.iter().filter(|v| v["passed"] != true).count();
        let reports: BTreeMap<_, _> = channels
            .into_iter()
            .map(|(name, ch)| (name, ch.finish(self.compact)))
            .collect();
        Ok(
            json!({"revision":p.revision,"first":first,"last":last,"frames":frames,"small_pixels":self.small_pixels,
            "samples":self.samples,"shutter":self.shutter,"plate_edges":self.plate_edges,"compact":self.compact,
            "compare":self.compare,"parts":self.parts,"reference_revision":reference.map(|r|r.revision),
            "anchors":{"channel":anchor_channel,"checked":points.len(),"failed":failed,"samples":points},
            "channels":reports,"elapsed_ms":start.elapsed().as_millis()}),
        )
    }
}

// Check additive coverage *before* clamping. Two solid overlapping splits
// would otherwise look indistinguishable from a clean partition.
fn reconstruction(master: &[f32], parts: &[&[f32]], width: usize) -> Value {
    let (mut missing, mut excess, mut over) = (0., 0., 0usize);
    let (mut gap, mut spill) = ((0., None), (0., None));
    for (i, &m) in master.iter().enumerate() {
        let d = parts.iter().map(|p| f64::from(p[i])).sum::<f64>() - f64::from(m);
        if d < 0. {
            missing -= d;
            if -d > gap.0 {
                gap = (-d, Some([i % width, i / width]));
            }
        } else {
            excess += d;
            if d > spill.0 {
                spill = (d, Some([i % width, i / width]));
            }
        }
        over += usize::from(d.abs() > 1. / 255.);
    }
    let (peak, worst) = if gap.0 > spill.0 { gap } else { spill };
    json!({"missing_pixels":missing,"excess_pixels":excess,"max_error":peak,"worst_xy":worst,
           "missing_xy":gap.1,"excess_xy":spill.1,"above_one_code":over})
}

#[cfg(test)]
mod tests {
    #[test]
    fn additive_comparison_preserves_overlaps_and_gaps() {
        let m = super::reconstruction(&[1., 0.75, 0.5], &[&[1., 0.25, 0.25], &[1., 0., 0.25]], 3);
        assert_eq!(m["missing_pixels"], 0.5);
        assert_eq!(m["excess_pixels"], 1.);
        assert_eq!(m["missing_xy"], serde_json::json!([1, 0]));
        assert_eq!(m["excess_xy"], serde_json::json!([0, 0]));
        assert_eq!(m["above_one_code"], 2);
    }
}
