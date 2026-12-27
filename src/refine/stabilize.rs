//! Temporal edge filtering. Registration is estimated from plate RGB only.
//! Neighbor alpha is sampled at the *same* subpixel locations as the RGB
//! used for the photometric veto. Never accumulate history across shots.
use crate::{model::V, motion::flow::Flow};
use anyhow::{Result, ensure};
use image::RgbImage;
use rayon::prelude::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

type Frame<'a> = (&'a RgbImage, &'a [f32]);

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum Mode {
    Symmetric,
    Causal,
}

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Stabilize {
    /// Symmetric requires two neighbors. Causal uses previous stabilized coverage.
    mode: Mode,
    /// Maximum blend with aligned coverage (0..1).
    strength: f32,
    /// Higher values reject more motion and color disagreement (0..1).
    sensitivity: f32,
    /// Width of the editable band on each side of an edge, in pixels (1..64).
    edge_width: usize,
    /// Maximum displacement in plate pixels per axis (1..128).
    search: u32,
    /// Maximum absolute alpha change per sample (0..1).
    max_correction: f32,
    /// Prevent crossing 50% coverage, including narrow holes and strands.
    preserve_contour: bool,
}

impl Default for Stabilize {
    fn default() -> Self {
        Self {
            mode: Mode::Symmetric,
            strength: 0.6,
            sensitivity: 0.4,
            edge_width: 4,
            search: 24,
            max_correction: 0.2,
            preserve_contour: true,
        }
    }
}

// Mark pixels adjacent to a coverage transition, then dilate by width-1.
// Two sliding windows keep work independent of the requested edge width.
// A uniform translucent region is an interior, just like solid foreground.
fn edge_band(a: &[f32], w: usize, width: usize) -> Vec<u8> {
    let h = a.len() / w;
    let r = width - 1;
    let mut mask = vec![0u8; a.len()];
    mask.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let mut end = 0;
        for x in 0..w {
            let i = y * w + x;
            let changed = |j: usize| (a[i] - a[j]).abs() > 1. / 255.;
            if (x > 0 && changed(i - 1))
                || (x + 1 < w && changed(i + 1))
                || (y > 0 && changed(i - w))
                || (y + 1 < h && changed(i + w))
            {
                let left = x.saturating_sub(r).max(end);
                end = (x + r + 1).min(w);
                row[left..end].fill(1);
            }
        }
    });
    if r == 0 {
        return mask;
    }
    let mut out = vec![0u8; a.len()];
    let mut sum = vec![0u8; w];
    for y in 0..h + r {
        if y > 2 * r {
            let j = (y - 2 * r - 1) * w;
            for (s, m) in sum.iter_mut().zip(&mask[j..j + w]) {
                *s -= m
            }
        }
        if y < h {
            for (s, m) in sum.iter_mut().zip(&mask[y * w..][..w]) {
                *s += m
            }
        }
        if y >= r {
            for (p, s) in out[(y - r) * w..][..w].iter_mut().zip(&sum) {
                *p = u8::from(*s > 0)
            }
        }
    }
    out
}

// Abrupt global color change plus loss of the source distribution. A moving
// camera alone can give large pixel differences, so require both tests.
fn scene_change(a: &RgbImage, b: &RgbImage) -> bool {
    let mut bins = [0i32; 512];
    let mut error = 0u32;
    let step = (a.len() / 3).div_ceil(8192);
    let mut n = 0;
    for (p, q) in a.pixels().zip(b.pixels()).step_by(step) {
        let bin = |rgb: [u8; 3]| {
            rgb.into_iter()
                .fold(0usize, |key, c| key * 8 + (c >> 5) as usize)
        };
        bins[bin(p.0)] += 1;
        bins[bin(q.0)] -= 1;
        error += (0..3).map(|k| u32::from(p[k].abs_diff(q[k]))).sum::<u32>();
        n += 1;
    }
    error > n * 3 * 46 && bins.iter().map(|b| b.unsigned_abs()).sum::<u32>() * 5 > n * 6
}

struct Grid {
    size: usize,
    cols: usize,
    cells: Vec<usize>,
    points: Vec<V>,
}

impl Grid {
    fn new(band: &[u8], w: usize) -> Self {
        let size = ((band.len() as f32 / 32000.).sqrt().ceil() as usize).max(8);
        let h = band.len() / w;
        let cols = w.div_ceil(size);
        let mut cells = Vec::new();
        let mut points = Vec::new();
        for y in (0..h).step_by(size) {
            for x in (0..w).step_by(size) {
                let (mut sx, mut sy, mut count) = (0, 0, 0);
                for yy in y..(y + size).min(h) {
                    for xx in x..(x + size).min(w) {
                        if band[yy * w + xx] != 0 {
                            sx += xx;
                            sy += yy;
                            count += 1;
                        }
                    }
                }
                cells.push(points.len());
                if let Some(count) = std::num::NonZeroUsize::new(count) {
                    points.push([(sx / count) as f32 + 0.5, (sy / count) as f32 + 0.5]);
                }
            }
        }
        Self {
            size,
            cols,
            cells,
            points,
        }
    }
    fn index(&self, x: usize, y: usize) -> usize {
        self.cells[(y / self.size) * self.cols + x / self.size]
    }
}

// Estimate a shared translation from distributed, round-trip checked plate
// features. Use it as a fallback only with a majority of agreeing features.
fn translation(mut hits: Vec<V>) -> Option<V> {
    let m = hits.len() / 2;
    if hits.len() < 5 {
        return None;
    }
    let d: V = std::array::from_fn(|k| {
        hits.select_nth_unstable_by(m, |a, b| a[k].total_cmp(&b[k]))
            .1[k]
    });
    let agree = hits
        .iter()
        .filter(|v| (v[0] - d[0]).powi(2) + (v[1] - d[1]).powi(2) <= 2.25)
        .count();
    (agree > m).then_some(d)
}

// Straight, textureless edges have no corner for LK. Match *normal* motion
// along the stronger image axis using RGB profiles. Require a unique minimum
// in both directions. The tangent remains deliberately unconstrained.
fn normal_motion(a: &RgbImage, b: &RgbImage, p: V, search: i32) -> Option<V> {
    let (x, y) = (p[0] as i32, p[1] as i32);
    let (w, h) = (a.width() as i32, a.height() as i32);
    if x < 4 || y < 4 || x + 4 >= w || y + 4 >= h {
        return None;
    }
    let profile = |im: &RgbImage, dx: i32, dy: i32, t: i32| {
        im.get_pixel((x + dx * t) as u32, (y + dy * t) as u32).0
    };
    let error =
        |a: [u8; 3], b: [u8; 3]| (0..3).map(|k| i32::from(a[k].abs_diff(b[k]))).sum::<i32>();
    let span = |dx, dy| error(profile(a, dx, dy, -4), profile(a, dx, dy, 4));
    let (gx, gy) = (span(1, 0), span(0, 1));
    if gx.max(gy) < 60 {
        return None;
    }
    let (dx, dy, start, end) = if gx > gy {
        (1, 0, x, w - x)
    } else {
        (0, 1, y, h - y)
    };
    let find = |a: &RgbImage, b: &RgbImage, at: i32| {
        let mut best = (i32::MAX, 0);
        let mut runner = i32::MAX;
        for t in (at - search).max(4 - start)..=(at + search).min(end - 5) {
            let mut cost = 0;
            for s in -4..=4 {
                cost += error(profile(a, dx, dy, at + s), profile(b, dx, dy, t + s));
                if cost >= runner {
                    break;
                }
            }
            if cost < best.0 {
                runner = best.0;
                best = (cost, t);
            } else {
                runner = runner.min(cost);
            }
        }
        (best.0 < 9 * 3 * 12 && runner - best.0 >= 12).then_some(best.1)
    };
    let t = find(a, b, 0)?;
    (find(b, a, t) == Some(0)).then_some([(dx * t) as f32, (dy * t) as f32])
}

struct Warp {
    global: Option<V>,
    local: Vec<Option<V>>,
    same: bool,
}

impl Warp {
    fn fit(a: &RgbImage, b: &RgbImage, grid: &Grid, search: u32) -> Result<Self> {
        let same = a == b;
        if same || a.width().min(a.height()) < 16 {
            return Ok(Self {
                global: None,
                local: vec![None; grid.points.len()],
                same,
            });
        }
        let mut flow = Flow::default();
        flow.advance(a, search)?;
        flow.advance(b, search)?;
        let corners = flow.corners([0., 0., a.width() as f32, a.height() as f32], 128);
        let displacements = |flow: &mut Flow, points: &[V]| {
            flow.track(points, None, search)
                .into_iter()
                .zip(points)
                .map(|(hit, p)| {
                    let hit = hit?;
                    (hit.error <= 12.).then_some([hit.pos[0] - p[0], hit.pos[1] - p[1]])
                })
                .collect::<Vec<_>>()
        };
        let global = translation(
            displacements(&mut flow, &corners)
                .into_iter()
                .flatten()
                .collect(),
        );
        let mut local = displacements(&mut flow, &grid.points);
        local.par_iter_mut().zip(&grid.points).for_each(|(d, &p)| {
            if d.is_none() {
                *d = normal_motion(a, b, p, search as i32)
            }
        });
        Ok(Self {
            global,
            local,
            same,
        })
    }
    fn info(&self) -> Value {
        json!({"translation":self.global,"local_matches":self.local.iter().flatten().count(),"identical_plate":self.same})
    }

    fn vote(
        &self,
        a: &RgbImage,
        other: Frame<'_>,
        idx: usize,
        i: usize,
        tol: f32,
    ) -> Option<(f32, f32)> {
        if self.same {
            return Some((other.1[i], 1.));
        }
        let (w, h) = (a.width() as usize, a.height() as usize);
        let (x, y) = (i % w, i / w);
        let local = self.local[idx];
        let d = local.or(self.global).unwrap_or([0., 0.]);
        let (u, v) = (x as f32 + d[0], y as f32 + d[1]);
        if u < 0. || v < 0. || u > (w - 1) as f32 || v > (h - 1) as f32 {
            return None;
        }
        let (tx, ty) = (u as usize, v as usize);
        let (fx, fy) = (u.fract(), v.fract());
        let (sx, sy) = (usize::from(fx != 0.), w * usize::from(fy != 0.));
        let j = ty * w + tx;
        let weights = [
            (1. - fx) * (1. - fy),
            fx * (1. - fy),
            (1. - fx) * fy,
            fx * fy,
        ];
        let samples = [
            (0, weights[0]),
            (sx, weights[1]),
            (sy, weights[2]),
            (sx + sy, weights[3]),
        ];
        let residual = |src: usize, dst: usize| {
            let mut error = 0f32;
            for c in 0..3 {
                let mut value = 0.;
                for (offset, weight) in samples {
                    value += other.0.as_raw()[3 * (dst + offset) + c] as f32 * weight;
                }
                error = error.max((value - a.as_raw()[3 * src + c] as f32).abs());
            }
            error
        };
        let mut error = residual(i, j);
        if error >= tol {
            return None;
        }
        // Same-colored occlusions and aperture failures can match one pixel.
        // Test a cross around it as well, including the stationary fallback.
        for (ok, offset) in [
            (x >= 2 && tx >= 2, -2),
            (x + 2 < w && tx + sx + 2 < w, 2),
            (y >= 2 && ty >= 2, -2 * (w as isize)),
            (
                y + 2 < h && ty + usize::from(fy != 0.) + 2 < h,
                2 * w as isize,
            ),
        ] {
            if ok {
                error = error.max(
                    0.65 * residual(i.wrapping_add_signed(offset), j.wrapping_add_signed(offset)),
                )
            }
        }
        if error >= tol {
            return None;
        }
        let target = samples
            .iter()
            .map(|&(offset, weight)| other.1[j + offset] * weight)
            .sum();
        let confidence = (1. - (error / tol).powi(2)).powi(2);
        Some((target, confidence))
    }
}

#[derive(Default)]
struct Stats {
    edge: usize,
    matched: usize,
    changed: usize,
    crossings: usize,
    peak: f32,
    total: f64,
}

impl Stats {
    fn merge(self, b: Self) -> Self {
        Self {
            edge: self.edge + b.edge,
            matched: self.matched + b.matched,
            changed: self.changed + b.changed,
            crossings: self.crossings + b.crossings,
            peak: self.peak.max(b.peak),
            total: self.total + b.total,
        }
    }
    fn report(
        self,
        mode: Mode,
        skip: Option<&str>,
        left: Option<&Warp>,
        right: Option<&Warp>,
    ) -> Value {
        json!({"mode":mode,"skipped":skip,"edge_pixels":self.edge,"matched_pixels":self.matched,
            "changed_pixels":self.changed,"contour_changes":self.crossings,"peak_delta":self.peak,
            "absolute_change":self.total,"previous":left.map(Warp::info),"next":right.map(Warp::info)})
    }
}

impl Stabilize {
    pub(super) fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("strength", self.strength),
            ("sensitivity", self.sensitivity),
            ("max_correction", self.max_correction),
        ] {
            ensure!((0.0..=1.0).contains(&v), "stabilize.{name} must be 0..1");
        }
        ensure!(
            (1..=64).contains(&self.edge_width),
            "stabilize.edge_width must be 1..64"
        );
        ensure!(
            (1..=128).contains(&self.search),
            "stabilize.search must be 1..128"
        );
        Ok(())
    }

    pub(super) fn symmetric(&self) -> bool {
        self.mode == Mode::Symmetric
    }

    fn blend(&self, mid: f32, (l, lc): (f32, f32), right: Option<(f32, f32)>) -> f32 {
        let (target, confidence) = if let Some((r, rc)) = right {
            // Do not smooth a monotone fade. Ambiguous disocclusions tend to
            // disagree between temporal directions, even after RGB checks.
            if (l - mid) * (r - mid) <= 0. {
                return mid;
            }
            let agreement = (1. - (l - r).abs() / (0.30 - 0.18 * self.sensitivity)).clamp(0., 1.);
            ((l + r) * 0.5, lc.min(rc) * agreement)
        } else {
            // One-sided history has no confirmation from the future. Fade
            // its influence to zero on large alpha changes to avoid trails.
            let agreement =
                ((0.62 - 0.32 * self.sensitivity - (l - mid).abs()) / 0.18).clamp(0., 1.);
            (l, lc * agreement)
        };
        let change = ((target - mid) * self.strength * confidence)
            .clamp(-self.max_correction, self.max_correction);
        let mut value = (mid + change).clamp(0., 1.);
        if self.preserve_contour && (value >= 0.5) != (mid >= 0.5) {
            value = if mid >= 0.5 {
                0.5
            } else {
                f32::from_bits(0.5f32.to_bits() - 1)
            };
        }
        value
    }

    pub(super) fn run(
        &self,
        current: Frame<'_>,
        previous: Option<Frame<'_>>,
        next: Option<Frame<'_>>,
    ) -> Result<(Vec<f32>, Value)> {
        self.validate()?;
        let (rgb, alpha) = current;
        let (w, h) = (rgb.width() as usize, rgb.height() as usize);
        let next = if self.symmetric() { next } else { None };
        ensure!(
            w > 0 && h > 0 && w * h == alpha.len(),
            "invalid stabilization dimensions"
        );
        for (plate, matte) in previous.into_iter().chain(next) {
            ensure!(
                plate.dimensions() == rgb.dimensions() && matte.len() == alpha.len(),
                "stabilization frame size changed"
            );
        }
        let skip = |reason: &str| {
            Ok((
                alpha.to_vec(),
                Stats::default().report(self.mode, Some(reason), None, None),
            ))
        };
        if self.strength == 0. || self.max_correction == 0. {
            return skip("disabled");
        }
        let Some(prev) = previous else {
            return skip("missing_previous");
        };
        if self.symmetric() && next.is_none() {
            return skip("missing_next");
        }
        let area = |a: &[f32]| {
            a.par_chunks(4096)
                .map(|p| p.iter().sum::<f32>() as f64)
                .sum::<f64>()
        };
        let current_area = area(alpha);
        for (other, a) in previous.into_iter().chain(next) {
            if scene_change(rgb, other) {
                return skip("scene_change");
            }
            let other_area = area(a);
            if current_area.min(other_area) <= 0.
                || current_area.min(other_area) < current_area.max(other_area) * 0.65
            {
                return skip("coverage_jump");
            }
        }
        let band = edge_band(alpha, w, self.edge_width);
        let grid = Grid::new(&band, w);
        if grid.points.is_empty() {
            return skip("no_edge");
        }
        let fit = |frame: Frame<'_>| Warp::fit(rgb, frame.0, &grid, self.search);
        let (left, right) = rayon::join(|| fit(prev), || next.map(fit).transpose());
        let (left, right) = (left?, right?);
        let tol = 20. - 16. * self.sensitivity;
        let mut out = alpha.to_vec();
        let stats = out
            .par_chunks_mut(w)
            .enumerate()
            .map(|(y, row)| {
                let mut stats = Stats::default();
                for (x, pixel) in row.iter_mut().enumerate() {
                    let i = y * w + x;
                    if band[i] == 0 {
                        continue;
                    }
                    stats.edge += 1;
                    let idx = grid.index(x, y);
                    let Some(l) = left.vote(rgb, prev, idx, i, tol) else {
                        continue;
                    };
                    let r = if let (Some(warp), Some(next)) = (&right, next) {
                        let Some(v) = warp.vote(rgb, next, idx, i, tol) else {
                            continue;
                        };
                        Some(v)
                    } else {
                        None
                    };
                    stats.matched += 1;
                    let value = self.blend(*pixel, l, r);
                    let delta = (value - *pixel).abs();
                    if delta < 0.5 / 65535. {
                        continue;
                    }
                    stats.changed += 1;
                    stats.crossings += usize::from((value >= 0.5) != (*pixel >= 0.5));
                    stats.peak = stats.peak.max(delta);
                    stats.total += f64::from(delta);
                    *pixel = value;
                }
                stats
            })
            .reduce(Stats::default, Stats::merge);
        Ok((
            out,
            stats.report(self.mode, None, Some(&left), right.as_ref()),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn edge(w: usize, h: usize, x: usize, level: f32) -> Vec<f32> {
        (0..w * h)
            .map(|i| {
                if i % w == x {
                    level
                } else {
                    f32::from(i % w > x)
                }
            })
            .collect()
    }
    fn plate(x0: u32) -> RgbImage {
        RgbImage::from_fn(160, 96, |x, _| Rgb([if x >= x0 { 190 } else { 20 }; 3]))
    }
    fn matte(x: usize, pulse: f32) -> Vec<f32> {
        edge(160, 96, x, pulse)
    }

    #[test]
    fn static_shimmer_is_limited_to_edges_and_bounded() {
        let p = RgbImage::new(160, 96);
        let mut clean = matte(80, 0.3);
        let mid = matte(80, 0.85);
        // An intentional *uniform* interior difference is outside the edge band.
        clean
            .iter_mut()
            .filter(|v| **v == 1.)
            .for_each(|v| *v = 0.95);
        let stable = Stabilize::default();
        let other = Some((&p, clean.as_slice()));
        let (out, stats) = stable.run((&p, &mid), other, other).unwrap();
        assert_eq!(stats["changed_pixels"], 96 * 5);
        assert!(
            out.iter()
                .zip(&mid)
                .all(|(&x, &y)| (x - y).abs() <= 0.20001)
        );
        assert_eq!(out[120], 1.);
        assert!((out[80] - 0.65).abs() < 0.0001);
        let mut strong = Stabilize {
            strength: 1.,
            max_correction: 1.,
            ..Default::default()
        };
        let (preserved, s) = strong.run((&p, &mid), other, other).unwrap();
        assert!(preserved[80] >= 0.5);
        assert_eq!(s["contour_changes"], 0);
        strong.preserve_contour = false;
        let (recovered, s) = strong.run((&p, &mid), other, other).unwrap();
        assert!((recovered[80] - 0.3).abs() < 0.0001);
        assert_eq!(s["contour_changes"], 96);
    }

    #[test]
    fn straight_edge_moves_with_camera_without_leaving_a_trail() {
        let (a, b, c) = (plate(73), plate(80), plate(87));
        let (x, y, z) = (matte(73, 0.6), matte(80, 0.6), matte(87, 0.6));
        let stable = Stabilize::default();
        let (out, stats) = stable
            .run((&b, &y), Some((&a, &x)), Some((&c, &z)))
            .unwrap();
        assert_eq!(stats["changed_pixels"], 0);
        assert_eq!(out, y);
        let pulse = matte(80, 0.79);
        let (out, stats) = stable
            .run((&b, &pulse), Some((&a, &x)), Some((&c, &z)))
            .unwrap();
        assert!(stats["changed_pixels"].as_u64().unwrap() >= 80, "{stats}");
        assert!((out[48 * 160 + 80] - 0.676).abs() < 0.0001);
        assert_eq!(out[48 * 160 + 73], 0.);
        assert_eq!(out[48 * 160 + 87], 1.);
    }

    #[test]
    fn camera_and_independent_local_motion_are_compensated() {
        let make = |t: i32| {
            let rgb = RgbImage::from_fn(320, 192, |x, y| {
                let mut x = x as f32;
                x -= if x > 225. {
                    -4. * t as f32
                } else {
                    3. * t as f32
                };
                let y = y as f32;
                let v = 125.
                    + 46. * (0.39 * x).sin()
                    + 41. * (0.51 * y).cos()
                    + 34. * (0.25 * x + 0.31 * y).sin();
                Rgb([v as u8; 3])
            });
            let alpha: Vec<f32> = (0..320 * 192)
                .map(|i| {
                    let x = i % 320;
                    let (l, r) = (110 + 3 * t, 260 - 4 * t);
                    if x == l || x == r {
                        if t == 0 { 0.8 } else { 0.6 }
                    } else {
                        f32::from(x > l && x < r)
                    }
                })
                .collect();
            (rgb, alpha)
        };
        let (a, b, c) = (make(-1), make(0), make(1));
        let (out, stats) = Stabilize::default()
            .run((&b.0, &b.1), Some((&a.0, &a.1)), Some((&c.0, &c.1)))
            .unwrap();
        assert!(stats["previous"]["translation"].is_array(), "{stats}");
        for x in [110, 260] {
            let recovered = (0..192).filter(|y| out[y * 320 + x] < 0.73).count();
            assert!(recovered > 115, "{x} only {recovered} recovered. {stats}");
        }
    }

    #[test]
    fn moving_wisp_color_and_disocclusion_veto_both_directions() {
        let mut b = plate(80);
        // Thin moving detail visible only in this frame, including a change
        // of hue that is easy to miss in a luma-only residual.
        let a = b.clone();
        let mut mid = matte(80, 0.6);
        for y in 18..70 {
            b.put_pixel(75, y, Rgb([60, 0, 20]));
            mid[y as usize * 160 + 75] = 0.32;
        }
        let other = matte(80, 0.6);
        let prev = Some((&a, other.as_slice()));
        let (out, _) = Stabilize::default().run((&b, &mid), prev, prev).unwrap();
        assert_eq!(out[48 * 160 + 75], 0.32);
        let next = matte(80, 0.95);
        let mid = matte(80, 0.42);
        let (out, _) = Stabilize::default()
            .run((&a, &mid), prev, Some((&a, &next)))
            .unwrap();
        assert_eq!(out, mid);
    }

    #[test]
    fn causal_and_symmetric_endpoints_fades_and_cuts() {
        let p = plate(80);
        let a = matte(80, 0.57);
        let b = matte(80, 0.69);
        let c = matte(80, 0.8);
        let prev = Some((&p, a.as_slice()));
        let sym = Stabilize::default();
        assert_eq!(sym.run((&p, &b), prev, None).unwrap().0, b);
        assert_eq!(sym.run((&p, &b), prev, Some((&p, &c))).unwrap().0, b);
        let causal: Stabilize = serde_json::from_value(json!({"mode":"causal"})).unwrap();
        let (out, stats) = causal.run((&p, &b), prev, None).unwrap();
        assert!((out[80] - 0.618).abs() < 0.0001, "{stats}");
        assert_eq!(causal.run((&p, &b), None, prev).unwrap().0, b);
        let blank = vec![0.; b.len()];
        assert_eq!(
            sym.run((&p, &blank), prev, prev).unwrap().1["skipped"],
            "coverage_jump"
        );
        let cut = RgbImage::from_pixel(160, 96, Rgb([255, 0, 0]));
        let (out, stats) = causal.run((&cut, &b), prev, None).unwrap();
        assert_eq!(stats["skipped"], "scene_change");
        assert_eq!(out, b);
    }

    #[test]
    fn bounds_constant_interiors_and_sensitivity() {
        let p = RgbImage::new(7, 3);
        let a = edge(7, 3, 3, 0.65);
        let b = edge(7, 3, 3, 0.8);
        let max_width = Stabilize {
            edge_width: 64,
            ..Default::default()
        };
        let prev = Some((&p, a.as_slice()));
        let (out, stats) = max_width.run((&p, &[0.6; 21]), prev, prev).unwrap();
        assert_eq!(out, [0.6; 21]);
        assert_eq!(stats["skipped"], "no_edge");
        let other = RgbImage::from_pixel(7, 3, Rgb([9; 3]));
        let (low, _) = max_width.run((&other, &b), prev, prev).unwrap();
        let sensitive = Stabilize {
            sensitivity: 1.,
            ..max_width
        };
        let (high, _) = sensitive.run((&other, &b), prev, prev).unwrap();
        assert!(low[3] < high[3]);
        assert_eq!(high, b);
        assert!(sensitive.run((&other, &b[..3]), prev, prev).is_err());
        assert!(
            Stabilize {
                strength: f32::NAN,
                ..sensitive
            }
            .validate()
            .is_err()
        );
        assert!(serde_json::from_value::<Stabilize>(json!({"typo":1})).is_err());
    }
}
