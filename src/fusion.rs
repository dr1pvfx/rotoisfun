//! Fuse a target selector and a detail matte without stacking their alphas.
//! The selector defines a trimap. Its uncertain band admits detail, optionally
//! corroborated by another estimate and local samples from the original plate.
use crate::{
    api::Run,
    media,
    model::{Mode, Project, Raster},
    render, store, temporal,
};
use anyhow::{Context, Result, ensure};
use clap::Args;
use image::{
    ImageEncoder, RgbImage,
    codecs::png::{CompressionType, FilterType, PngEncoder},
};
use rayon::prelude::*;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

fn erode() -> u16 {
    8
}
fn dilate() -> u16 {
    16
}
fn samples() -> u32 {
    1
}
fn shutter() -> f64 {
    0.5
}

#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Fuse {
    project: PathBuf,
    /// Named channel identifying the subject. Can be splines, rasters or both.
    #[arg(long)]
    base: String,
    /// Whole-subject soft alpha channel. Required unless trimap_only is set.
    #[arg(long)]
    detail: Option<String>,
    /// Additional independent estimate to suppress strong detail outliers.
    #[arg(long)]
    support: Option<String>,
    /// Spatial trust in the detail channel. Zero retains the selector.
    #[arg(long)]
    confidence: Option<String>,
    /// Artist foreground channel. Sets a minimum alpha before the holdout.
    #[arg(long)]
    core: Option<String>,
    /// Artist occlusion mask applied last, with fractional coverage.
    #[arg(long)]
    holdout: Option<String>,
    /// New directory for PNG sequences, report and standalone review project.
    #[arg(long)]
    output: PathBuf,
    /// Make only the 0/128/255 trimap for an external matting model.
    #[arg(long)]
    #[serde(default)]
    trimap_only: bool,
    /// Width of the inner uncertainty band in plate pixels (0..512).
    #[arg(long, default_value_t = 8)]
    #[serde(default = "erode")]
    erode: u16,
    /// Width of the outer uncertainty band in plate pixels (0..512).
    #[arg(long, default_value_t = 16)]
    #[serde(default = "dilate")]
    dilate: u16,
    /// Maximum local plate-color correction of the detail estimate (0..0.5).
    /// Defaults to 0 for temporal stability. Inactive without a linked plate.
    #[arg(long, default_value_t = 0.)]
    #[serde(default)]
    refine: f32,
    #[arg(long)]
    first: Option<i32>,
    #[arg(long)]
    last: Option<i32>,
    #[arg(long, default_value_t = 1)]
    #[serde(default = "samples")]
    samples: u32,
    #[arg(long, default_value_t = 0.5)]
    #[serde(default = "shutter")]
    shutter: f64,
}

const UNKNOWN: u8 = 128;
pub(crate) fn class(a: f32) -> u8 {
    if a <= 0.01 {
        0
    } else if a >= 0.99 {
        255
    } else {
        UNKNOWN
    }
}

// Approximate distance to the other side of a hard edge or to a soft pixel.
// Two 3-4 chamfer sweeps, independent of radius. A frame edge only counts
// if there is actually a change of coverage inside the plate.
pub(crate) fn distances(labels: &[u8], w: usize) -> Vec<u16> {
    let len = labels.len();
    let mut dist = vec![u16::MAX; len];
    for backward in [false, true] {
        for k in 0..len {
            let i = if backward { len - 1 - k } else { k };
            if labels[i] == UNKNOWN {
                dist[i] = 0;
                continue;
            }
            let mut d = dist[i];
            let mut check = |offset: usize, cost: u16| {
                let j = if backward { i + offset } else { i - offset };
                let delta = if labels[i] == labels[j] { dist[j] } else { 0 };
                d = d.min(delta.saturating_add(cost));
            };
            let x = k % w;
            if x > 0 {
                check(1, 3);
            }
            if k >= w {
                check(w, 3);
                if x > 0 {
                    check(w + 1, 4);
                }
                if x + 1 < w {
                    check(w - 1, 4);
                }
            }
            dist[i] = d;
        }
    }
    dist
}

pub(crate) fn smooth(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

pub(crate) fn weight(class: u8, distance: u16, inner: u16, outer: u16) -> f32 {
    if class == UNKNOWN {
        return 1.;
    }
    let radius = if class == 0 { outer } else { inner };
    if distance > 3 * radius {
        return 0.;
    }
    // Taper the outer part of each band to avoid a secondary contour.
    smooth((radius as f32 + 1. - distance as f32 / 3.) / (radius as f32 * 0.4).max(1.))
}

#[derive(Default)]
struct Color {
    sum: [f32; 3],
    energy: f32,
    n: usize,
}

impl Color {
    fn push(&mut self, rgb: [u8; 3]) {
        for (total, v) in self.sum.iter_mut().zip(rgb) {
            *total += v as f32;
            self.energy += (v as f32).powi(2);
        }
        self.n += 1;
    }
    fn mean(self) -> Option<[f32; 3]> {
        if self.n < 3 {
            return None;
        }
        let mean = self.sum.map(|c| c / self.n as f32);
        let variance = self.energy / self.n as f32 - mean.iter().map(|v| v * v).sum::<f32>();
        // Textured regions give unreliable colors for solving partial alpha.
        (variance < 3. * 14. * 14.).then_some(mean)
    }
}

// Use only plate colors at points the two estimators agree are clear or solid.
// This projects a disputed pixel onto the local background-to-foreground line.
// It never averages alphas across the edge or replaces undisputed coverage.
pub(crate) struct Evidence<'a> {
    pub(crate) image: &'a RgbImage,
    pub(crate) base: &'a [f32],
    pub(crate) detail: &'a [f32],
}
impl Evidence<'_> {
    pub(crate) fn estimate(&self, i: usize) -> Option<f32> {
        let (w, h) = (self.image.width() as usize, self.image.height() as usize);
        let (x, y) = (i % w, i / w);
        let mut fg = Color::default();
        let mut bg = Color::default();
        for r in [1isize, 3, 6, 12, 24] {
            for (dx, dy) in [
                (0, r),
                (0, -r),
                (r, 0),
                (-r, 0),
                (r, r),
                (r, -r),
                (-r, r),
                (-r, -r),
            ] {
                let (u, v) = (x.wrapping_add_signed(dx), y.wrapping_add_signed(dy));
                if u >= w || v >= h {
                    continue;
                }
                let j = v * w + u;
                let group = match (class(self.base[j]), class(self.detail[j])) {
                    (0, 0) => &mut bg,
                    (255, 255) => &mut fg,
                    _ => continue,
                };
                group.push(self.image.get_pixel(u as u32, v as u32).0);
            }
            if fg.n >= 3 && bg.n >= 3 {
                break;
            }
        }
        let (f, b) = (fg.mean()?, bg.mean()?);
        let pixel = self.image.get_pixel(x as u32, y as u32).0;
        let mut contrast = 0.;
        let mut projection = 0.;
        for c in 0..3 {
            contrast += (f[c] - b[c]).powi(2);
            projection += (pixel[c] as f32 - b[c]) * (f[c] - b[c]);
        }
        if contrast < 3. * 40. * 40. {
            return None;
        }
        let a = (projection / contrast).clamp(0., 1.);
        (0..3)
            .all(|c| (pixel[c] as f32 - (b[c] + a * (f[c] - b[c]))).abs() <= 12.)
            .then_some(a)
    }
}

#[derive(Default)]
struct Counts {
    unknown: u64,
    changed: u64,
    disputed: u64,
    refined: u64,
    conflicts: u64,
}
impl Counts {
    fn add(mut self, other: Self) -> Self {
        self.unknown += other.unknown;
        self.changed += other.changed;
        self.disputed += other.disputed;
        self.refined += other.refined;
        self.conflicts += other.conflicts;
        self
    }
}

// Report an actionable full-plate crop, not just a global count. At most
// one tile survives each frame. Strict comparisons break ties in scan order.
pub(crate) fn largest_dispute(disagreement: &[f32], w: usize) -> Option<([usize; 4], usize)> {
    let h = disagreement.len() / w;
    let mut peak = None;
    for y in (0..h).step_by(32) {
        let rows = (h - y).min(32);
        for x in (0..w).step_by(32) {
            let cols = (w - x).min(32);
            let count = (y..y + rows)
                .map(|row| {
                    let i = row * w + x;
                    disagreement[i..i + cols]
                        .iter()
                        .filter(|&&d| d > 0.25)
                        .count()
                })
                .sum::<usize>();
            if count > 0 && peak.is_none_or(|(_, n)| count > n) {
                peak = Some(([x, y, cols, rows], count));
            }
        }
    }
    peak
}

pub(crate) fn save_trimap(path: &Path, p: &Project, pixels: &[u8]) -> Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    PngEncoder::new_with_quality(&mut file, CompressionType::Fast, FilterType::Up).write_image(
        pixels,
        p.width,
        p.height,
        image::ExtendedColorType::L8,
    )?;
    file.flush()?;
    Ok(())
}

impl Fuse {
    fn select(&self, p: &mut Project) -> Result<()> {
        ensure!(
            self.erode <= 512 && self.dilate <= 512,
            "erode and dilate must be 0..512"
        );
        ensure!((0.0..=0.5).contains(&self.refine), "refine must be 0..0.5");
        if self.trimap_only {
            ensure!(
                self.detail.is_none() && self.support.is_none() && self.confidence.is_none(),
                "omit detail, support and confidence for trimap_only"
            );
        } else {
            ensure!(
                self.detail.is_some(),
                "detail channel required unless trimap_only"
            );
        }
        let mut names = HashSet::new();
        for name in [
            Some(&self.base),
            self.detail.as_ref(),
            self.support.as_ref(),
            self.confidence.as_ref(),
            self.core.as_ref(),
            self.holdout.as_ref(),
        ]
        .into_iter()
        .flatten()
        {
            ensure!(
                names.insert(name),
                "use a distinct named channel for each fusion input"
            );
            ensure!(
                p.rasters.iter().any(|r| r.channel == *name && r.enabled)
                    || p.shapes.iter().any(|s| s.channel == *name && s.enabled),
                "expected an enabled named channel, got {name:?}"
            );
        }
        // Exclude unrelated, potentially heavy or offline layers from rendering.
        p.shapes.retain(|s| names.contains(&s.channel));
        p.rasters.retain(|r| names.contains(&r.channel));
        Ok(())
    }

    fn frame(
        &self,
        p: &Project,
        n: i32,
        dir: &Path,
        scan: &mut temporal::Scan,
    ) -> Result<FrameResult> {
        let mut render = render::render(p, n as f64, self.samples, self.shutter)?;
        let base = &render.channels[&self.base];
        let channel = |name: &Option<String>| name.as_ref().map(|k| render.channels[k].as_slice());
        let support = channel(&self.support);
        let confidence = channel(&self.confidence);
        let core = channel(&self.core);
        let holdout = channel(&self.holdout);
        let detail = channel(&self.detail);
        // A missing detail estimate or full-white flash must not remove
        // or expand the entire edge. If the base vanishes there is no target.
        let dropout = detail.is_some_and(|d| {
            (d.iter().all(|&a| a == 0.) && base.iter().any(|&a| a > 0.))
                || (d.iter().all(|&a| a == 1.) && base.iter().any(|&a| a < 1.))
        });
        let plate = if !self.trimap_only && !dropout && self.refine > 0. && p.source.is_some() {
            Some(media::plate(p, n)?)
        } else {
            None
        };
        let evidence = plate.as_ref().zip(detail).map(|(image, detail)| Evidence {
            image,
            base,
            detail,
        });
        let mut labels: Vec<u8> = base.par_iter().map(|&a| class(a)).collect();
        let dist = distances(&labels, p.width as usize);
        let counts = render
            .alpha
            .par_iter_mut()
            .zip(labels.par_iter_mut())
            .enumerate()
            .fold(Counts::default, |mut counts, (i, (out, label))| {
                let mut trust = weight(*label, dist[i], self.erode, self.dilate);
                let min = core.map_or(0., |c| c[i]);
                let cut = holdout.map_or(0., |h| h[i]);
                if min > 0. && cut > 0. {
                    counts.conflicts += 1;
                }
                // Hard artist strokes set known trimap regions. Preserve
                // fractional controls for the final full-precision operation.
                *label = if cut == 1. {
                    0
                } else if min == 1. && cut == 0. {
                    255
                } else if trust > 0. || min > 0. || cut > 0. {
                    UNKNOWN
                } else {
                    *label
                };
                counts.unknown += u64::from(*label == UNKNOWN);
                let Some(detail) = detail else { return counts };
                let (a, d) = (base[i], detail[i]);
                let diff = (a - d).abs();
                counts.disputed += u64::from(diff > 0.25);
                if dropout {
                    trust = 0.;
                }
                if let Some(c) = confidence {
                    trust *= c[i];
                }
                if let Some(s) = support {
                    // A third matte votes against the detail only if it is
                    // substantially closer to the base. Keep subtle hairs.
                    let opposition = (s[i] - d).abs() - (s[i] - a).abs();
                    trust *= 1. - smooth((opposition - 0.25) / 0.5);
                }
                let mut corrected = d;
                if trust > 0.
                    && diff > 0.01
                    && min < 1.
                    && cut < 1.
                    && let Some(fit) = evidence.as_ref().and_then(|e| e.estimate(i))
                {
                    corrected += (fit - d).clamp(-self.refine, self.refine);
                    counts.refined += u64::from((corrected - d).abs() >= 1. / 65535.);
                }
                let fused = a + trust * (corrected - a);
                *out = fused.max(min) * (1. - cut);
                counts.changed += u64::from((*out * 65535.).round() != (a * 65535.).round());
                counts
            })
            .reduce(Counts::default, Counts::add);
        save_trimap(&dir.join(format!("trimap.{n:04}.png")), p, &labels)?;
        let mut tile = None;
        if let Some(d) = detail {
            scan.push(n, p.width as usize, &render.alpha);
            render.gray_png(&dir.join(format!("matte.{n:04}.png")), "alpha")?;
            render
                .alpha
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, a)| *a = (base[i] - d[i]).abs());
            render.gray_png(&dir.join(format!("disagreement.{n:04}.png")), "alpha")?;
            if counts.disputed > 0 {
                tile = largest_dispute(&render.alpha, p.width as usize);
            }
        }
        Ok(FrameResult {
            counts,
            dropout,
            tile,
        })
    }
}

struct FrameResult {
    counts: Counts,
    dropout: bool,
    tile: Option<([usize; 4], usize)>,
}

impl Run for Fuse {
    fn run(self) -> Result<Value> {
        let mut p = store::load(&self.project)?;
        let first = self.first.unwrap_or(p.first);
        let last = self.last.unwrap_or(p.last);
        p.range(first, last)?;
        self.select(&mut p)?;
        let output = store::resolve(&self.output)?;
        ensure!(
            !output.try_exists()? && !output.is_symlink(),
            "choose a new fusion output directory"
        );
        let parent = output.parent().context("missing output parent")?;
        fs::create_dir_all(parent)?;
        let dir = tempfile::Builder::new()
            .prefix(".roto-fusion-")
            .tempdir_in(parent)?;
        let mut scan = temporal::Scan::default();
        let mut total = Counts::default();
        let mut peak = None;
        let mut peak_tile = None;
        let mut dropouts = 0;
        let mut first_dropouts = vec![];
        for n in first..=last {
            let FrameResult {
                counts,
                dropout,
                tile,
            } = self.frame(&p, n, dir.path(), &mut scan)?;
            if let Some((crop, pixels)) = tile
                && peak_tile.is_none_or(|(_, _, count)| pixels > count)
            {
                peak_tile = Some((n, crop, pixels));
            }
            if counts.disputed > 0 && peak.is_none_or(|(_, count)| counts.disputed > count) {
                peak = Some((n, counts.disputed));
            }
            if dropout {
                dropouts += 1;
                if first_dropouts.len() < 100 {
                    first_dropouts.push(n);
                }
            }
            total = total.add(counts);
        }
        let mut report = json!({
            "revision":p.revision, "first":first, "last":last, "frames":last-first+1,
            "width":p.width, "height":p.height, "output":output,
            "trimap":output.join("trimap.####.png"), "unknown_pixels":total.unknown,
            "core_holdout_overlap_pixels":total.conflicts,
            "settings":{"base":self.base,"detail":self.detail,"support":self.support,
                "confidence":self.confidence,"core":self.core,"holdout":self.holdout,
                "trimap_only":self.trimap_only,"erode":self.erode,"dilate":self.dilate,
                "refine":self.refine,"samples":self.samples,"shutter":self.shutter}
        });
        if !self.trimap_only {
            // Keep the original frame origin: movie indexing is relative to p.first.
            // Limit the new raster to the exact interval written above.
            let review = Project {
                revision: 0,
                shapes: vec![],
                last,
                rasters: vec![Raster {
                    id: "Fused matte".into(),
                    channel: "fused".into(),
                    mode: Mode::Add,
                    source: "matte.####.png".into(),
                    component: "luma".into(),
                    enabled: true,
                    first,
                    last,
                }],
                ..p
            };
            review.validate()?;
            fs::write(
                dir.path().join("fused.roto"),
                serde_json::to_vec_pretty(&review)?,
            )?;
            report["project"] = json!(output.join("fused.roto"));
            report["source"] = json!(output.join("matte.####.png"));
            report["component"] = json!("luma");
            report["disagreement"] = json!(output.join("disagreement.####.png"));
            report["changed_pixels"] = json!(total.changed);
            report["plate_refinement"] = json!(review.source.is_some() && self.refine > 0.);
            report["refined_pixels"] = json!(total.refined);
            report["disputed_pixels"] = json!(total.disputed);
            report["peak_disagreement"] =
                json!(peak.map(|(frame, pixels)| json!({"frame":frame,"pixels":pixels})));
            report["review_tile"] =
                json!(peak_tile.map(
                    |(frame, crop, pixels)| json!({"frame":frame,"crop":crop,"pixels":pixels})
                ));
            report["detail_dropouts"] = json!(dropouts);
            report["first_detail_dropouts"] = json!(first_dropouts);
            report["qc"] = scan.finish();
        }
        fs::write(
            dir.path().join("fusion.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
        ensure!(
            !output.try_exists()? && !output.is_symlink(),
            "fusion output appeared during scan"
        );
        fs::rename(dir.path(), output)?;
        Ok(report)
    }
}
