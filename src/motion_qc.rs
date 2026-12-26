//! Plate-aware review of local alpha reversals. The source of motion is RGB,
//! never the matte being evaluated. The legacy centroid scan stays intact.
//! A repair always reads the original neighbors and writes a new sequence.
use crate::{
    model::{Project, V},
    motion::flow::Flow,
    store,
};
use anyhow::{Context, Result, ensure};
use image::{
    RgbImage,
    codecs::png::{CompressionType, FilterType, PngEncoder},
};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};
use tempfile::TempDir;

const BLOCK: usize = 8;
const SEARCH: u32 = 24;
const MAX_EXAMPLES: usize = 100;
type Peak = Option<crate::temporal::Peak>;

struct Frame {
    n: i32,
    rgb: RgbImage,
    alpha: Vec<f32>,
    area: f64,
}

struct Delivery {
    dir: TempDir,
    output: PathBuf,
}

impl Delivery {
    fn new(path: &Path) -> Result<Self> {
        let output = store::resolve(path)?;
        ensure!(
            !output.try_exists()?,
            "choose a new repair output directory"
        );
        let parent = output.parent().context("missing output parent")?;
        fs::create_dir_all(parent)?;
        let dir = tempfile::Builder::new()
            .prefix(".roto-repair-")
            .tempdir_in(parent)?;
        Ok(Self { dir, output })
    }
    fn write(&self, n: i32, w: usize, values: &[f32]) -> Result<()> {
        let mut file = BufWriter::new(File::create(
            self.dir.path().join(format!("matte.{n:04}.png")),
        )?);
        let pixels: Vec<u16> = values.iter().map(|&v| (v * 65535. + 0.5) as u16).collect();
        let image = image::ImageBuffer::<image::Luma<u16>, _>::from_raw(
            w as u32,
            (values.len() / w) as u32,
            pixels,
        )
        .context("invalid repair dimensions")?;
        image.write_with_encoder(PngEncoder::new_with_quality(
            &mut file,
            CompressionType::Fast,
            FilterType::Up,
        ))?;
        file.flush()?;
        Ok(())
    }
}

pub struct Review {
    frames: Vec<Frame>,
    width: usize,
    delivery: Option<Delivery>,
    cap: f32,
    recover: bool,
    crossings: usize,
    classes: [usize; 3],
    protected: usize,
    windows: usize,
    events: Vec<Value>,
    pulses: Vec<Value>,
    pulse_count: usize,
    before: f64,
    residual: f64,
    strongest: Option<Value>,
    changes: Vec<Value>,
    changed_frames: usize,
    changed: usize,
    peak: f32,
    total: f64,
    after: crate::temporal::Scan,
}

impl Review {
    pub fn new(
        p: &Project,
        first: i32,
        last: i32,
        path: Option<&Path>,
        cap: Option<f32>,
        recover: bool,
    ) -> Result<Self> {
        ensure!(
            p.source.is_some(),
            "motion-aware QC requires a linked plate"
        );
        ensure!(
            last - first >= 2,
            "motion-aware QC needs at least three frames"
        );
        ensure!(
            p.width.min(p.height) >= 24,
            "motion-aware QC needs a plate at least 24x24"
        );
        let cap = cap.unwrap_or(0.20);
        ensure!(
            cap.is_finite() && cap > 0. && cap <= 1.,
            "max_correction must be in (0,1]"
        );
        Ok(Self {
            frames: Vec::with_capacity(3),
            width: p.width as usize,
            delivery: path.map(Delivery::new).transpose()?,
            cap,
            recover,
            crossings: 0,
            classes: [0; 3],
            protected: 0,
            windows: 0,
            events: vec![],
            pulses: vec![],
            pulse_count: 0,
            before: 0.,
            residual: 0.,
            strongest: None,
            changes: vec![],
            changed_frames: 0,
            changed: 0,
            peak: 0.,
            total: 0.,
            after: Default::default(),
        })
    }
    pub fn push(
        &mut self,
        n: i32,
        rgb: RgbImage,
        alpha: &[f32],
        area: f64,
        peak: Peak,
    ) -> Result<()> {
        if self.frames.is_empty() {
            if let Some(d) = &self.delivery {
                d.write(n, self.width, alpha)?;
            }
            self.after.push(n, self.width, alpha);
        }
        self.frames.push(Frame {
            n,
            rgb,
            alpha: alpha.to_vec(),
            area,
        });
        let [a, b, c] = self.frames.as_slice() else {
            return Ok(());
        };
        let mut fixed = b.alpha.clone();
        // Do not try to rebuild a dropout, blink or large coverage transition.
        let protected = [a.area, b.area, c.area]
            .windows(2)
            .any(|p| p[0].min(p[1]) == 0. || (p[0] - p[1]).abs() > 0.25 * p[0]);
        let stats = if protected {
            self.protected += 1;
            Stats::default()
        } else {
            analyze(a, b, c, peak, self.cap, self.recover, &mut fixed)?
        };
        self.windows += 1;
        if let Some(event) = peak {
            let [x, y] = event.origin;
            let score = event.score;
            let t = stats.tile;
            // Lack of texture or a failed match is not evidence of stability.
            let (idx, reason) = if t.suspect >= 2. {
                (1, "suspect_jitter")
            } else if t.moving >= score as f32 * 0.5
                && ((t.valid >= score as f32 * 0.75 && t.supported >= score as f32 * (2. / 3.))
                    || t.color >= score as f32 * 0.8)
            {
                (0, "plate_motion")
            } else {
                (2, "uncertain")
            };
            self.classes[idx] += 1;
            if self.events.len() < MAX_EXAMPLES {
                self.events.push(json!({"frame":b.n,"tile_origin":[x,y],"classification":reason,
                    "raw_reversal_pixels":score,"supported_weight":t.supported,"color_weight":t.color,"tracked_weight":t.valid,
                    "moving_weight":t.moving,"suspect_pixels":t.suspect}));
            }
        }
        // The global winner can be a moving curl while a different part of
        // the frame pulses. Report these independently rather than treating
        // a supported peak as a verdict on the entire matte.
        if stats.patch.0 >= 2.0 {
            self.pulse_count += 1;
            let info = json!({"frame":b.n,"tile_origin":stats.patch.1,"reversal_pixels":stats.patch.0,"residual_pixels":stats.patch.2});
            if self.pulses.len() < MAX_EXAMPLES {
                self.pulses.push(info.clone());
            }
            if self
                .strongest
                .as_ref()
                .is_none_or(|v| v["reversal_pixels"].as_f64().unwrap_or_default() < stats.patch.0)
            {
                self.strongest = Some(info);
            }
        }
        self.before += stats.before;
        self.residual += stats.residual;
        if stats.changed > 0 {
            self.crossings += stats.crossings;
            self.changed_frames += 1;
            self.changed += stats.changed;
            self.total += stats.total;
            self.peak = self.peak.max(stats.peak);
            if self.changes.len() < MAX_EXAMPLES {
                self.changes.push(json!({"frame":b.n,"pixels":stats.changed,"peak":stats.peak,"xy":stats.xy,"absolute_change":stats.total}));
            }
        }
        self.after.push(b.n, self.width, &fixed);
        if let Some(d) = &self.delivery {
            d.write(b.n, self.width, &fixed)?;
        }
        self.frames.remove(0);
        Ok(())
    }
    pub fn finish(mut self) -> Result<Value> {
        let last = self.frames.last().context("empty motion scan")?;
        self.after.push(last.n, self.width, &last.alpha);
        let mut report = json!({
            "checked_windows":self.windows,"protected_windows":self.protected,
            "local_peaks":self.classes.iter().sum::<usize>(),
            "plate_motion":self.classes[0],"suspect_jitter":self.classes[1],"uncertain":self.classes[2],
            "first_events":self.events,
            "review_local_peaks":self.classes[1]+self.classes[2],
            "pulses":{"frames":self.pulse_count,"strongest":self.strongest,"first":self.pulses},
            "repair":{"written":self.delivery.is_some(),"max_correction":self.cap,
                "recover_detail":self.recover,"contour_changes":self.crossings,"changed_frames":self.changed_frames,"changed_pixels":self.changed,"peak_delta":self.peak,
                "reversal_pixels_before":self.before,"reversal_pixels_after":self.residual,
                "absolute_change":self.total,"first_changes":self.changes,
                "raw_temporal_after":self.after.finish()["temporal"]}
        });
        if let Some(d) = self.delivery {
            d.write(last.n, self.width, &last.alpha)?;
            ensure!(
                !d.output.try_exists()?,
                "repair output appeared during scan"
            );
            fs::rename(d.dir.path(), &d.output)?;
            report["repair"]["output"] = json!(d.output);
            report["repair"]["source"] = json!(d.output.join("matte.####.png"));
            report["repair"]["component"] = json!("luma");
        }
        Ok(report)
    }
}

#[derive(Default)]
struct Tile {
    valid: f32,
    color: f32,
    moving: f32,
    supported: f32,
    suspect: f32,
}
#[derive(Default)]
struct Stats {
    crossings: usize,
    tile: Tile,
    before: f64,
    residual: f64,
    patch: (f64, [usize; 2], f64),
    changed: usize,
    total: f64,
    peak: f32,
    xy: [usize; 2],
}

fn track(
    center: &RgbImage,
    neighbor: &RgbImage,
    points: &[V],
    peak: Peak,
) -> Result<Vec<Option<V>>> {
    let mut flow = Flow::default();
    flow.advance(center, SEARCH)?;
    flow.advance(neighbor, SEARCH)?;
    let mut tracks: Vec<Option<V>> = flow
        .track(points, None, SEARCH)
        .into_iter()
        .zip(points)
        .map(|(hit, p)| {
            let hit = hit?;
            (hit.error <= 12.).then_some([hit.pos[0] - p[0], hit.pos[1] - p[1]])
        })
        .collect();
    // Recover ambiguous LK matches around the actual alert with a second
    // reverse-checked patch search. Restrict its cost to this neighborhood.
    if let Some(event) = peak {
        let [x, y] = event.origin;
        let retry: Vec<usize> = (0..points.len())
            .filter(|&i| {
                tracks[i].is_none()
                    && (points[i][0] - x as f32 - 8.).abs() <= 13.
                    && (points[i][1] - y as f32 - 8.).abs() <= 13.
            })
            .collect();
        if !retry.is_empty() {
            let query: Vec<V> = retry.iter().map(|&i| points[i]).collect();
            let hits = crate::motion::dense::track(center, neighbor, &query, SEARCH)?;
            for (i, hit) in retry.into_iter().zip(hits) {
                tracks[i] = hit.map(|q| [q[0] - points[i][0], q[1] - points[i][1]]);
            }
        }
    }
    Ok(tracks)
}

#[derive(Clone, Copy)]
struct Match {
    alpha: f32,
    error: f32,
}

// Sample both alpha and plate at exactly the same subpixel position. The
// independent plate residual guards against occlusion and sampling blur.
fn sample(frame: &Frame, x: usize, y: usize, [dx, dy]: V, color: [u8; 3]) -> Option<Match> {
    let (w, h) = frame.rgb.dimensions();
    let (u, v) = (x as f32 + dx, y as f32 + dy);
    if u < 0. || v < 0. || u >= (w - 1) as f32 || v >= (h - 1) as f32 {
        return None;
    }
    let (du, dv) = (u.fract(), v.fract());
    let stride = w as usize;
    let i = v as usize * stride + u as usize;
    let mut alpha = 0.;
    let mut rgb = [0f32; 3];
    for (j, weight) in [
        (i, (1. - du) * (1. - dv)),
        (i + 1, du * (1. - dv)),
        (i + stride, (1. - du) * dv),
        (i + stride + 1, du * dv),
    ] {
        alpha += weight * frame.alpha[j];
        for (k, c) in rgb.iter_mut().enumerate() {
            *c += weight * frame.rgb.as_raw()[j * 3 + k] as f32;
        }
    }
    let error = (0..3)
        .map(|k| (rgb[k] - color[k] as f32).abs())
        .fold(0., f32::max);
    Some(Match { alpha, error })
}

/// A test independent of flow for a high-contrast, locally uniform background.
/// Fit Y = background + alpha * contrast on each neighbor *without the center
/// frame*. Reject textured or low-variance fits and inconsistent endpoints.
/// This model can veto a change, never generate replacement pixels.
struct Profile {
    background: f64,
    contrast: f64,
}

impl Profile {
    fn fit(frame: &Frame, x: usize, y: usize) -> Option<Self> {
        let (w, h) = (frame.rgb.width() as usize, frame.rgb.height() as usize);
        let mut sums = [0f64; 6];
        for yy in y.saturating_sub(16)..(y + 16).min(h) {
            for xx in x.saturating_sub(16)..(x + 16).min(w) {
                let i = yy * w + xx;
                let a = frame.alpha[i] as f64;
                let l = luma(frame.rgb.get_pixel(xx as u32, yy as u32).0);
                sums[0] += 1.;
                sums[1] += a;
                sums[2] += l;
                sums[3] += a * a;
                sums[4] += l * l;
                sums[5] += a * l;
            }
        }
        let [n, sa, sl, aa, ll, al] = sums;
        let va = aa - sa * sa / n;
        let vl = ll - sl * sl / n;
        let cov = al - sa * sl / n;
        if va < 0.15 * 0.15 * n || vl <= 0. || cov * cov < 0.97 * va * vl {
            return None;
        }
        let contrast = cov / va;
        if contrast.abs() < 40. {
            return None;
        }
        Some(Self {
            background: (sl - contrast * sa) / n,
            contrast,
        })
    }
    fn pair(a: &Frame, c: &Frame, x: usize, y: usize) -> Option<Self> {
        let p = Self::fit(a, x, y)?;
        let q = Self::fit(c, x, y)?;
        let offset = p.background - q.background;
        if offset.abs() > 10. || (offset + p.contrast - q.contrast).abs() > 10. {
            return None;
        }
        Some(Self {
            background: (p.background + q.background) * 0.5,
            contrast: (p.contrast + q.contrast) * 0.5,
        })
    }
    fn agrees(&self, rgb: [u8; 3], alpha: f32) -> bool {
        let prediction = ((luma(rgb) - self.background) / self.contrast).clamp(0., 1.);
        (prediction - alpha as f64).abs() < 0.085
    }
}
fn luma([r, g, b]: [u8; 3]) -> f64 {
    (77. * r as f64 + 150. * g as f64 + 29. * b as f64) / 256.
}

fn reversal(l: f32, b: f32, r: f32) -> f32 {
    (b - l.max(r)).max(l.min(r) - b).max(0.)
}

fn analyze(
    a: &Frame,
    b: &Frame,
    c: &Frame,
    peak: Peak,
    cap: f32,
    recover: bool,
    fixed: &mut [f32],
) -> Result<Stats> {
    let (w, h) = (b.rgb.width() as usize, b.rgb.height() as usize);
    let mut stats = Stats::default();
    let mut blocks = Vec::new();
    for y in (0..h).step_by(BLOCK) {
        for x in (0..w).step_by(BLOCK) {
            let mut active = peak.is_some_and(|e| {
                let [px, py] = e.origin;
                x < px + 16 && y < py + 16 && x + BLOCK > px && y + BLOCK > py
            });
            if !active {
                active = (y..(y + BLOCK).min(h)).any(|yy| {
                    let i = yy * w + x;
                    (i..i + BLOCK.min(w - x)).any(|i| {
                        (a.alpha[i] - b.alpha[i])
                            .abs()
                            .max((c.alpha[i] - b.alpha[i]).abs())
                            > 0.035
                    })
                });
            }
            if active {
                blocks.push([x, y]);
            }
        }
    }
    if blocks.is_empty() {
        return Ok(stats);
    }
    let points: Vec<V> = blocks
        .iter()
        .map(|&[x, y]| {
            [
                (x + BLOCK / 2).min(w - 1) as f32 + 0.5,
                (y + BLOCK / 2).min(h - 1) as f32 + 0.5,
            ]
        })
        .collect();
    let (prev, next) = rayon::join(
        || track(&b.rgb, &a.rgb, &points, peak),
        || track(&b.rgb, &c.rgb, &points, peak),
    );
    let profile = peak.and_then(|e| Profile::pair(a, c, e.origin[0] + 8, e.origin[1] + 8));
    let mut seeds = if recover {
        vec![None; w.div_ceil(BLOCK) * h.div_ceil(BLOCK)]
    } else {
        Vec::new()
    };
    // Keep sparse comparisons for scoring after both passes. Only trusted
    // samples from the original three frames contribute to this measure.
    let mut scores = Vec::new();
    let index = |x: usize, y: usize| (y / BLOCK) * w.div_ceil(BLOCK) + x / BLOCK;
    for (([x, y], left), right) in blocks.into_iter().zip(prev?).zip(next?) {
        let mut signed = 0.;
        let mut count = 0;
        let mut local_profile = None;
        let mut pulse = 0.;

        for yy in y..(y + BLOCK).min(h) {
            for xx in x..(x + BLOCK).min(w) {
                let vote = peak.map_or(0., |p| p.vote(xx, yy, w, [&a.alpha, &b.alpha, &c.alpha]));
                let i = yy * w + xx;
                let rgb = b.rgb.get_pixel(xx as u32, yy as u32).0;
                let mid = b.alpha[i];
                let color_support =
                    vote > 0. && profile.as_ref().is_some_and(|p| p.agrees(rgb, mid));
                if color_support {
                    stats.tile.color += vote;
                }
                let (Some(dl), Some(dr)) = (left, right) else {
                    continue;
                };
                let Some(l) = sample(a, xx, yy, dl, rgb) else {
                    continue;
                };
                let Some(r) = sample(c, xx, yy, dr, rgb) else {
                    continue;
                };
                let rev = reversal(l.alpha, mid, r.alpha);
                let error = l.error.max(r.error);
                // A plate change of comparable magnitude can explain the change
                // in coverage, even when the warp cannot reproduce it exactly.
                let unexpected = (rev - 0.045 - error / 110.).max(0.);
                if vote > 0. {
                    stats.tile.valid += vote;
                    if dl[0].hypot(dl[1]).max(dr[0].hypot(dr[1])) > 0.35 {
                        stats.tile.moving += vote;
                    }
                    if unexpected < 0.035 && error <= 18. {
                        stats.tile.supported += vote;
                    }
                    if error <= 10. && !color_support {
                        stats.tile.suspect += unexpected.min(vote);
                    }
                }
                let spread = (l.alpha - r.alpha).abs();
                if color_support || unexpected <= 0.015 || error > 10. || spread > 0.18 {
                    continue;
                }
                let local = local_profile
                    .get_or_insert_with(|| Profile::pair(a, c, x + BLOCK / 2, y + BLOCK / 2));
                if local.as_ref().is_some_and(|p| p.agrees(rgb, mid)) {
                    continue;
                }
                // Smooth confidence rolloff rather than averaging across edges.
                let trust = ((10. - error) / 5.).min(1.)
                    * ((0.18 - spread) / 0.10).min(1.)
                    * ((unexpected - 0.015) / 0.04).min(1.);
                let target = (l.alpha + r.alpha) * 0.5;
                // Keep the 50% contour, including single-pixel gaps and strands.
                // Bound in integer output codes so even sub-code caps are honored.
                let value = bounded(mid, mid + trust * (target - mid), cap, true);
                scores.push((i, l.alpha, r.alpha));
                signed += rev.copysign(mid - target);
                count += 1;
                pulse += rev as f64;

                if code(value) == code(mid) {
                    continue;
                }
                fixed[i] = value;
            }
        }
        if recover
            && pulse >= 2.
            && count >= 8
            && signed.abs() >= pulse as f32 * 0.85
            && let (Some(dl), Some(dr)) = (left, right)
        {
            seeds[index(x, y)] = Some(Seed {
                dl,
                dr,
                sign: signed.signum(),
            });
        }
        stats.before += pulse;

        if pulse > stats.patch.0 {
            stats.patch = (pulse, [x, y], 0.);
        }
    }
    if recover {
        recover_detail([a, b, c], &seeds, cap, fixed);
    }
    let [px, py] = stats.patch.1;
    for (i, l, r) in scores {
        let residual = reversal(l, fixed[i], r) as f64;
        stats.residual += residual;
        if index(i % w, i / w) == index(px, py) {
            stats.patch.2 += residual;
        }
    }
    for (i, (&mid, &v)) in b.alpha.iter().zip(fixed.iter()).enumerate() {
        if v == mid {
            continue;
        }
        let change = code(v).abs_diff(code(mid)) as f32 / 65535.;
        stats.changed += 1;
        stats.crossings += usize::from((code(mid) >= 32768) != (code(v) >= 32768));
        stats.total += change as f64;
        if change > stats.peak {
            stats.peak = change;
            stats.xy = [i % w, i / w];
        }
    }
    Ok(stats)
}

#[derive(Clone, Copy)]
struct Seed {
    dl: V,
    dr: V,
    sign: f32,
}

// A strong one-direction pulse can close a translucent gap completely.
// Permit threshold crossings only with independent local evidence on both
// sides of a soft pixel. Always predict from the original frames.
fn recover_detail([a, b, c]: [&Frame; 3], seeds: &[Option<Seed>], cap: f32, fixed: &mut [f32]) {
    let (w, h) = (b.rgb.width() as usize, b.rgb.height() as usize);
    let index = |x: usize, y: usize| (y / BLOCK) * w.div_ceil(BLOCK) + x / BLOCK;
    for (i, seed) in seeds.iter().enumerate() {
        let Some(&Seed { dl, dr, sign }) = seed.as_ref() else {
            continue;
        };
        let cx = i % w.div_ceil(BLOCK) * BLOCK + BLOCK / 2;
        let cy = i / w.div_ceil(BLOCK) * BLOCK + BLOCK / 2;
        for y in cy.saturating_sub(15).max(1)..(cy + 16).min(h - 1) {
            for x in cx.saturating_sub(15).max(1)..(cx + 16).min(w - 1) {
                let j = y * w + x;
                let mid = b.alpha[j];
                if !(0.01..0.99).contains(&mid) {
                    continue;
                }
                // Only the closest cluster votes. Do not iterate predictions.
                let dist = |u: usize, v: usize| x.abs_diff(u).pow(2) + y.abs_diff(v).pow(2);
                let d = dist(cx, cy);
                if d > 225 {
                    continue;
                }
                let mut closest = (d, i);
                for v in (y.saturating_sub(16) / BLOCK)..=((y + 16).min(h - 1) / BLOCK) {
                    for u in (x.saturating_sub(16) / BLOCK)..=((x + 16).min(w - 1) / BLOCK) {
                        let idx = index(u * BLOCK, v * BLOCK);
                        if seeds[idx].is_some() {
                            closest = closest
                                .min((dist(u * BLOCK + BLOCK / 2, v * BLOCK + BLOCK / 2), idx));
                        }
                    }
                }
                if closest.1 != i {
                    continue;
                }
                let Some(l) = detail_match(b, a, x, y, dl) else {
                    continue;
                };
                let Some(r) = detail_match(b, c, x, y, dr) else {
                    continue;
                };
                let spread = (l.alpha - r.alpha).abs();
                let target = (l.alpha + r.alpha) * 0.5;
                if spread > 0.26
                    || (mid - target) * sign < 0.10
                    || reversal(l.alpha, mid, r.alpha) < 0.055
                {
                    continue;
                }
                if Profile::pair(a, c, x, y)
                    .is_some_and(|p| p.agrees(b.rgb.get_pixel(x as u32, y as u32).0, mid))
                {
                    continue;
                }
                let trust = ((0.26 - spread) / 0.10).min(1.)
                    * ((15. - l.error.max(r.error)) / 7.).clamp(0., 1.);
                let value = bounded(mid, mid + trust * (target - mid), cap, false);
                if code(value) != code(mid) && (value - mid).abs() > (fixed[j] - mid).abs() {
                    fixed[j] = value;
                }
            }
        }
    }
}

fn code(v: f32) -> i32 {
    (v * 65535. + 0.5) as u16 as i32
}

fn bounded(mid: f32, goal: f32, cap: f32, lock: bool) -> f32 {
    let max_step = (cap as f64 * 65535.).floor() as i32;
    let current = code(mid);
    let next = current + (code(goal) - current).clamp(-max_step, max_step);
    let next = if !lock {
        next
    } else if current >= 32768 {
        next.max(32768)
    } else {
        next.min(32767)
    };
    next as f32 / 65535.
}

// Refine a nearby flow estimate against the center and its four neighbors.
// Only the plate determines the match. The returned alpha is sampled at
// that point, with no averaging across the patch.
fn detail_match(center: &Frame, neighbor: &Frame, x: usize, y: usize, seed: V) -> Option<Match> {
    let mut best = 22.;
    let mut hit = None;
    for dy in -3..=3 {
        for dx in -3..=3 {
            let delta = [seed[0] + dx as f32 * 0.5, seed[1] + dy as f32 * 0.5];
            let at = |u: usize, v: usize| {
                sample(
                    neighbor,
                    u,
                    v,
                    delta,
                    center.rgb.get_pixel(u as u32, v as u32).0,
                )
            };
            let Some(mut m) = at(x, y) else { continue };
            if m.error > 13. {
                continue;
            }
            let mut cost = m.error * 0.5;
            for (u, v) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                cost += 0.125 * at(u, v).map_or(255., |q| q.error);
            }
            cost += 0.32 * (dx * dx + dy * dy) as f32;
            if cost < best {
                best = cost;
                m.error = cost;
                hit = Some(m);
            }
        }
    }
    hit.filter(|m| m.error < 14.)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn gradient(background: f32, contrast: f32) -> Frame {
        let alpha: Vec<f32> = (0..1024).map(|i| (i % 32) as f32 / 31.).collect();
        let rgb = RgbImage::from_fn(32, 32, |x, y| {
            let l = (background + contrast * alpha[(y * 32 + x) as usize]).round() as u8;
            image::Rgb([l; 3])
        });
        Frame {
            n: 0,
            rgb,
            alpha,
            area: 512.,
        }
    }

    #[test]
    fn color_veto_needs_coverage_contrast_and_stable_lighting() {
        let a = gradient(200., -150.);
        let c = gradient(204., -152.);
        let p = Profile::pair(&a, &c, 16, 16).unwrap();
        assert!(p.agrees([126; 3], 0.5));
        assert!(!p.agrees([126; 3], 0.9));
        assert!(Profile::pair(&a, &gradient(230., -150.), 16, 16).is_none());
        assert!(Profile::pair(&a, &gradient(200., -100.), 16, 16).is_none());
        assert!(Profile::fit(&gradient(125., 10.), 16, 16).is_none());
        let mut flat = gradient(200., -150.);
        flat.alpha.fill(0.5);
        assert!(Profile::fit(&flat, 16, 16).is_none());
    }
}
