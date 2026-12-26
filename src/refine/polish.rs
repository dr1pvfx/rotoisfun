//! Single-frame operations. Keep the leveled selector separate from the
//! binary work image so cleanup never quantizes the raw output by accident.
use crate::{fusion, guided};
use anyhow::{Result, ensure};
use image::{ImageBuffer, Luma, RgbImage, imageops};
use rayon::prelude::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Cleanup {
    pub(super) black: f32,
    pub(super) white: f32,
    pub(super) gamma: f32,
    /// Binary cutoff, normalized to 0..1. Zero still excludes pure black.
    pub(super) threshold: f32,
    /// Optional channel limiting binary cleanup to coverage at or above 50%.
    pub(super) region: Option<String>,
    /// Remove foreground components up to this area in pixels.
    pub(super) remove_islands: usize,
    /// Fill enclosed background components up to this area in pixels.
    pub(super) fill_holes: usize,
    /// Majority filter radius in plate pixels.
    pub(super) smooth: usize,
    /// Signed growth in plate pixels. A negative value shrinks.
    pub(super) grow: i16,
}

impl Default for Cleanup {
    fn default() -> Self {
        Self {
            black: 0.,
            white: 1.,
            gamma: 1.,
            threshold: 0.5,
            region: None,
            remove_islands: 0,
            fill_holes: 0,
            smooth: 0,
            grow: 0,
        }
    }
}

fn check_levels(black: f32, white: f32, gamma: f32) -> Result<()> {
    ensure!(
        black >= 0. && black < white && white <= 1. && (0.1..=10.).contains(&gamma),
        "levels require 0 <= black < white <= 1 and gamma 0.1..10"
    );
    Ok(())
}

fn levels(alpha: &mut [f32], black: f32, white: f32, gamma: f32) {
    if (black, white, gamma) == (0., 1., 1.) {
        return;
    }
    alpha.par_chunks_mut(8192).for_each(|chunk| {
        for v in chunk {
            let a = ((*v - black) / (white - black)).clamp(0., 1.);
            *v = if gamma == 1. {
                a
            } else {
                a.powf(gamma.recip())
            };
        }
    });
}

// Flood whole horizontal spans. Save spans for relabeling only while a
// component still qualifies, so a large solid matte needs little scratch.
// Treat diagonal strands as connected and the background as four-connected.
fn components(mask: &mut [u8], w: usize, h: usize, target: u8, limit: usize) {
    if limit == 0 {
        return;
    }
    let visited = target ^ 1;
    let diagonal = usize::from(target == 255);
    let mut pending = Vec::new();
    let mut spans = Vec::new();
    for seed in 0..mask.len() {
        if mask[seed] != target {
            continue;
        }
        spans.clear();
        pending.push(seed);
        let mut area = 0;
        let mut border = false;
        while let Some(i) = pending.pop() {
            if mask[i] != target {
                continue;
            }
            let y = i / w;
            let row = y * w;
            let (mut left, mut right) = (i, i + 1);
            while left > row && mask[left - 1] == target {
                left -= 1;
            }
            while right < row + w && mask[right] == target {
                right += 1;
            }
            mask[left..right].fill(visited);
            area += right - left;
            border |= target == 0 && (left == row || right == row + w || y == 0 || y + 1 == h);
            if area <= limit && !border {
                spans.push(left..right);
            }

            let start = (left - row).saturating_sub(diagonal);
            let stop = (right - row + diagonal).min(w);
            let mut visit = |base: usize| {
                let mut inside = false;
                for (offset, &p) in mask[base + start..base + stop].iter().enumerate() {
                    if !inside && p == target {
                        pending.push(base + start + offset);
                    }
                    inside = p == target;
                }
            };
            if y > 0 {
                visit(row - w);
            }
            if y + 1 < h {
                visit(row + w);
            }
        }
        if area <= limit && !border {
            for span in spans.drain(..) {
                mask[span].fill(255 - target);
            }
        }
    }
    for p in mask {
        if *p == visited {
            *p = target;
        }
    }
}

impl Cleanup {
    pub(super) fn validate(&self) -> Result<()> {
        check_levels(self.black, self.white, self.gamma)?;
        ensure!(
            (0.0..=1.).contains(&self.threshold),
            "threshold must be in 0..1"
        );
        ensure!(
            self.remove_islands <= 1_000_000 && self.fill_holes <= 1_000_000,
            "remove_islands and fill_holes must be in 0..1000000"
        );
        ensure!(
            self.smooth <= 50 && (-50..=50).contains(&self.grow),
            "smooth radius must be in 0..50, grow in -50..50"
        );
        Ok(())
    }

    pub(super) fn run(&self, raw: &[f32], w: usize, h: usize) -> (Vec<f32>, Vec<f32>) {
        let mut soft = raw.to_vec();
        levels(&mut soft, self.black, self.white, self.gamma);
        let mut mask: Vec<u8> = soft
            .iter()
            .map(|&a| {
                if a > 0. && a >= self.threshold {
                    255
                } else {
                    0
                }
            })
            .collect();
        components(&mut mask, w, h, 255, self.remove_islands);
        components(&mut mask, w, h, 0, self.fill_holes);
        if self.smooth > 0 {
            let field: Vec<_> = mask.iter().map(|&v| v as f32).collect();
            let average = guided::mean(&field, w, self.smooth);
            for (p, value) in mask.iter_mut().zip(average) {
                *p = if value >= 127.5 { 255 } else { 0 };
            }
        }
        if self.grow != 0 {
            let distance = fusion::distances(&mask, w);
            let value = if self.grow > 0 { 255 } else { 0 };
            for (p, d) in mask.iter_mut().zip(distance) {
                if d <= 3 * self.grow.unsigned_abs() {
                    *p = value;
                }
            }
        }
        (
            soft,
            mask.into_iter()
                .map(|p| if p == 255 { 1. } else { 0. })
                .collect(),
        )
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Finish {
    /// Luminance-guided regression radius. Zero bypasses the filter.
    pub(super) guided_radius: usize,
    pub(super) epsilon: f32,
    /// Gaussian sigma in pixels. Broad feathers use three sliding box passes.
    pub(super) feather: f32,
    /// Fractional displacement [right, down] in plate pixels.
    pub(super) offset: [f32; 2],
    pub(super) black: f32,
    pub(super) white: f32,
    pub(super) gamma: f32,
}

impl Default for Finish {
    fn default() -> Self {
        Self {
            guided_radius: 0,
            epsilon: 0.001,
            feather: 0.,
            offset: [0., 0.],
            black: 0.,
            white: 1.,
            gamma: 1.,
        }
    }
}

/// One full finishing preset. Missing controls take their neutral defaults
/// independently at each key.
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct FinishKey {
    frame: i32,
    finish: Finish,
}

impl FinishKey {
    pub(super) fn check(keys: &[Self], first: i32, last: i32) -> Result<()> {
        let mut previous = None;
        for key in keys {
            let frame = key.frame;
            ensure!(
                (first..=last).contains(&frame),
                "finish_keys frame {frame} outside {first}..={last}"
            );
            ensure!(
                previous.is_none_or(|f| f < frame),
                "finish_keys must be strictly increasing at frame {frame}"
            );
            key.finish
                .validate()
                .map_err(|error| anyhow::anyhow!("finish_keys frame {frame}: {error}"))?;
            previous = Some(frame);
        }
        Ok(())
    }
}

// Pull from the input at the inverse displacement. Outside is transparent.
fn translate(alpha: &[f32], w: usize, h: usize, offset: [f32; 2]) -> Vec<f32> {
    let [dx, dy] = offset.map(|v| (-v).floor() as isize);
    let [tx, ty] = [-offset[0] - dx as f32, -offset[1] - dy as f32];
    let mut out = vec![0.; alpha.len()];
    let at = |x: isize, y: isize| {
        if (x as usize) < w && (y as usize) < h {
            alpha[y as usize * w + x as usize]
        } else {
            0.
        }
    };
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let y = y as isize + dy;
        for (x, a) in row.iter_mut().enumerate() {
            let x = x as isize + dx;
            let horizontal = |v| (1. - tx) * at(x, v) + tx * at(x + 1, v);
            *a = (1. - ty) * horizontal(y) + ty * horizontal(y + 1);
        }
    });
    out
}

impl Finish {
    /// Sample validated keys independently of render order. The base preset
    /// anchors the range start unless a key already occupies that frame.
    pub(super) fn at(&self, first: i32, keys: &[FinishKey], frame: i32) -> Self {
        let n = keys.partition_point(|k| k.frame <= frame);
        let (start, a) = keys[..n]
            .last()
            .map_or((first, self), |k| (k.frame, &k.finish));
        let Some(next) = keys.get(n) else {
            return a.clone();
        };
        if frame <= start {
            return a.clone();
        }
        let b = &next.finish;
        let t = (f64::from(frame) - f64::from(start)) / (f64::from(next.frame) - f64::from(start));
        let mix = |x: f32, y: f32| ((1. - t) * f64::from(x) + t * f64::from(y)) as f32;
        let white = mix(a.white, b.white);
        Self {
            guided_radius: mix(a.guided_radius as f32, b.guided_radius as f32).round() as usize,
            epsilon: mix(a.epsilon, b.epsilon),
            feather: mix(a.feather, b.feather),
            offset: std::array::from_fn(|i| mix(a.offset[i], b.offset[i])),
            // Even adjacent legal endpoints can round to the same f32.
            black: mix(a.black, b.black).min(white.next_down()),
            white,
            gamma: mix(a.gamma, b.gamma),
        }
    }

    pub(super) fn validate(&self) -> Result<()> {
        check_levels(self.black, self.white, self.gamma)?;
        ensure!(
            self.guided_radius <= 48 && (1e-6..=0.1).contains(&self.epsilon),
            "guided_radius 0..48, epsilon 0.000001..0.1"
        );
        ensure!(
            (0.0..=100.).contains(&self.feather)
                && self.offset.iter().all(|v| (-100.0..=100.).contains(v)),
            "feather 0..100, offset -100..100 pixels per axis"
        );
        Ok(())
    }
    pub(super) fn run(&self, plate: &RgbImage, alpha: &[f32]) -> Vec<f32> {
        let (w, h) = plate.dimensions();
        let mut pixels = if self.guided_radius == 0 {
            alpha.to_vec()
        } else {
            guided::filter(
                &guided::luminance(plate),
                alpha,
                w as usize,
                self.guided_radius,
                self.epsilon,
            )
        };
        // At sigma < 0.1 the first off-center tap weighs less than 2e-22.
        if self.feather >= 0.1 {
            let plane =
                ImageBuffer::<Luma<f32>, _>::from_raw(w, h, pixels).expect("matched plate size");
            let blurred = if self.feather <= 6. {
                imageops::blur(&plane, self.feather)
            } else {
                imageops::fast_blur(&plane, self.feather)
            };
            pixels = blurred.into_raw();
            for a in &mut pixels {
                *a = a.clamp(0., 1.);
            }
        }
        if self.offset != [0., 0.] {
            pixels = translate(&pixels, w as usize, h as usize, self.offset);
        }
        levels(&mut pixels, self.black, self.white, self.gamma);
        pixels
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Smooth {
    /// Edge fitting radius in plate pixels. Zero bypasses this stage.
    pub(super) radius: f32,
    /// RGB range scale. Zero gives spatial smoothing with no color guidance.
    pub(super) smoothness: f32,
    /// Strength of recovery for narrow notches connected to the background.
    pub(super) open_gaps: f32,
    /// Minimum normalized RMS RGB contrast across a notch.
    pub(super) color_threshold: f32,
}

impl Default for Smooth {
    fn default() -> Self {
        Self {
            radius: 2.,
            smoothness: 0.05,
            open_gaps: 0.5,
            color_threshold: 0.1,
        }
    }
}

fn contrast2(a: [u8; 3], b: [u8; 3]) -> f32 {
    a.into_iter()
        .zip(b)
        .map(|(x, y)| (x as f32 - y as f32).powi(2))
        .sum::<f32>()
        / (3. * 255. * 255.)
}

const AXES: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (1, -1)];

struct Guide<'a> {
    colors: &'a [[u8; 3]],
    hard: &'a [f32],
    width: usize,
    height: usize,
}

impl Guide<'_> {
    fn index(&self, x: isize, y: isize) -> Option<usize> {
        (x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height)
            .then(|| y as usize * self.width + x as usize)
    }

    // A plausible notch has two similar foreground banks and a path to
    // exposed background along which the plate color stays close to ours.
    // The path check protects isolated patterns inside a shirt or a car.
    fn notch(&self, x: isize, y: isize, reach: isize, threshold: f32) -> f32 {
        let c = self.colors[y as usize * self.width + x as usize];
        for (dx, dy) in AXES {
            let Some(left) = self.index(x - dx * reach, y - dy * reach) else {
                continue;
            };
            let Some(right) = self.index(x + dx * reach, y + dy * reach) else {
                continue;
            };
            if self.hard[left] == 0. || self.hard[right] == 0. {
                continue;
            }
            let (a, b) = (self.colors[left], self.colors[right]);
            let delta = contrast2(c, a).min(contrast2(c, b));
            if delta <= threshold * threshold || contrast2(a, b) > 0.25 * delta {
                continue;
            }
            for sign in [-1, 1] {
                for step in 1..=3 * reach {
                    let Some(j) = self.index(x - sign * dy * step, y + sign * dx * step) else {
                        break;
                    };
                    if contrast2(c, self.colors[j]) > delta * 0.16 {
                        break;
                    }
                    if self.hard[j] == 0. {
                        return ((delta.sqrt() - threshold) / 0.1).clamp(0., 1.);
                    }
                }
            }
        }
        0.
    }
}

impl Smooth {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            (0.0..=16.).contains(&self.radius) && (0.0..=0.2).contains(&self.smoothness),
            "radius 0..16, smoothness 0..0.2"
        );
        ensure!(
            (0.0..=1.).contains(&self.open_gaps) && (0.0..=1.).contains(&self.color_threshold),
            "open_gaps and color_threshold must be in 0..1"
        );
        Ok(())
    }

    pub(super) fn run(&self, plate: &RgbImage, hard: &[f32]) -> Vec<f32> {
        if self.radius == 0. || hard.iter().all(|&a| a == hard[0]) {
            return hard.to_vec();
        }
        let guide = Guide {
            colors: plate.as_raw().as_chunks::<3>().0,
            hard,
            width: plate.width() as usize,
            height: plate.height() as usize,
        };
        let labels: Vec<_> = hard.iter().map(|&a| if a > 0. { 255 } else { 0 }).collect();
        let distances = fusion::distances(&labels, guide.width);
        drop(labels);
        // Joint bilateral fit on eight rays. Neighbors farther from the
        // selector boundary have more influence on a misplaced edge pixel.
        let reach = self.radius.ceil() as isize;
        let mut stencil = vec![];
        for (dx, dy) in AXES {
            for step in 1..=reach {
                let (u, v) = (dx * step, dy * step);
                let spatial = 1. - (u * u + v * v) as f32 / (self.radius + 1.).powi(2);
                if spatial > 0. {
                    stencil.push((u, v, spatial));
                    stencil.push((-u, -v, spatial));
                }
            }
        }
        let mut out = hard.to_vec();
        let scale = self.smoothness.powi(2).max(1e-8);
        out.par_chunks_mut(guide.width)
            .enumerate()
            .for_each(|(row, line)| {
                for (col, a) in line.iter_mut().enumerate() {
                    let i = row * guide.width + col;
                    let distance = distances[i] as f32 / 3.;
                    let (x, y) = (col as isize, row as isize);
                    if distance < self.radius + 1. {
                        let mut sum = hard[i];
                        let mut total = 1.;
                        for &(dx, dy, spatial) in &stencil {
                            let Some(j) = guide.index(x + dx, y + dy) else {
                                continue;
                            };
                            let affinity = if self.smoothness == 0. {
                                1.
                            } else {
                                scale / (scale + contrast2(guide.colors[i], guide.colors[j]))
                            };
                            let confidence = (distances[j] as f32 / 3.).min(self.radius + 1.);
                            let weight = spatial * (affinity * confidence).powi(2);
                            sum += weight * hard[j];
                            total += weight;
                        }
                        *a += (sum / total - hard[i]) * (self.radius + 1. - distance).min(1.);
                    }
                    if self.open_gaps > 0. && hard[i] > 0. && distance <= 3. * reach as f32 {
                        // Interpolate the two integer search radii. A subpixel
                        // change in radius must not pop a whole notch open.
                        let high = guide.notch(x, y, reach, self.color_threshold);
                        let fraction = reach as f32 - self.radius;
                        let low = if fraction > 0. && distance <= 3. * (reach - 1) as f32 {
                            guide.notch(x, y, reach - 1, self.color_threshold)
                        } else {
                            0.
                        };
                        let gap = high + fraction * (low - high);
                        *a = a.min(1. - self.open_gaps * gap);
                    }
                }
            });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    use serde_json::json;

    #[test]
    fn finish_samples_the_start_preset_keys_and_hold_in_any_order() {
        let base = Finish {
            epsilon: 0.002,
            offset: [-2., 2.],
            ..Default::default()
        };
        let keys: Vec<FinishKey> = serde_json::from_value(json!([
            {"frame": 0, "finish": {"guided_radius": 5, "epsilon": 0.006, "feather": 2.,
                "offset": [3., -4.], "black": 0.25, "white": 0.75, "gamma": 3.}},
            {"frame": 4, "finish": {}}
        ]))
        .unwrap();
        FinishKey::check(&keys, -2, 8).unwrap();
        assert_eq!(base.at(-2, &[], 8), base);
        assert_eq!(base.at(-2, &keys, 8), Finish::default());
        assert_eq!(base.at(-2, &keys, 0), keys[0].finish);
        assert_eq!(base.at(-2, &keys, 1).offset, [2.25, -3.]);
        assert_eq!(base.at(-2, &keys, -2), base);
        assert_eq!(
            base.at(-2, &keys, -1),
            Finish {
                guided_radius: 3,
                epsilon: 0.004,
                feather: 1.,
                offset: [0.5, -1.],
                black: 0.125,
                white: 0.875,
                gamma: 2.,
            }
        );
        // A key at the start overrides the base even on a one-frame job.
        FinishKey::check(&keys[..1], 0, 0).unwrap();
        assert_eq!(base.at(0, &keys[..1], 0), keys[0].finish);
    }

    #[test]
    fn finish_keys_reject_ambiguous_frames_and_invalid_presets() {
        let key = |frame| FinishKey {
            frame,
            finish: Finish::default(),
        };
        for keys in [
            vec![key(0)],
            vec![key(4)],
            vec![key(3), key(2)],
            vec![key(2), key(2)],
        ] {
            assert!(FinishKey::check(&keys, 1, 3).is_err());
        }
        let mut bad = key(2);
        bad.finish.white = 0.;
        let err = FinishKey::check(&[bad], 1, 3).unwrap_err();
        assert!(err.to_string().contains("frame 2"));
        for invalid in [
            json!({"frame":1}),
            json!({"frame":1,"finish":{},"blend":"step"}),
            json!({"frame":1,"finish":{"missing":0}}),
        ] {
            assert!(serde_json::from_value::<FinishKey>(invalid).is_err());
        }
    }

    #[test]
    fn finish_interpolation_keeps_a_nonzero_levels_range_after_rounding() {
        let black = 0.5f32.next_up();
        let base = Finish {
            black,
            white: black.next_up(),
            ..Default::default()
        };
        let keys = [FinishKey {
            frame: 2,
            finish: Finish {
                black: base.white,
                white: base.white.next_up(),
                ..Default::default()
            },
        }];
        let sample = base.at(0, &keys, 1);
        sample.validate().unwrap();
        let alpha = sample.run(&RgbImage::new(2, 1), &[sample.black, sample.white]);
        assert_eq!(alpha, [0., 1.]);
    }

    #[test]
    fn disabled_stages_and_input_levels_preserve_soft_coverage() {
        let raw = [0., 0.125, 0.25, 0.5, 0.75, 1.];
        let cleanup: Cleanup = serde_json::from_value(json!({})).unwrap();
        let (soft, hard) = cleanup.run(&raw, 6, 1);
        assert_eq!(soft, raw);
        assert_eq!(hard, [0., 0., 0., 1., 1., 1.]);
        let plate = RgbImage::new(6, 1);
        assert_eq!(Finish::default().run(&plate, &soft), soft);
        assert_eq!(
            Smooth {
                radius: 0.,
                ..Default::default()
            }
            .run(&plate, &hard),
            hard
        );
        let levels: Cleanup =
            serde_json::from_value(json!({"black":0.125,"white":0.625,"gamma":2.,"threshold":0.5}))
                .unwrap();
        let (soft, hard) = levels.run(&raw, 6, 1);
        assert_eq!(soft, [0., 0., 0.5, 0.75f32.sqrt(), 1., 1.]);
        assert_eq!(hard, [0., 0., 1., 1., 1., 1.]);
    }

    #[test]
    fn keep_diagonal_strands_and_border_openings() {
        let mut raw = vec![0.; 11 * 8];
        for y in 1..7 {
            raw[y * 11 + 4..y * 11 + 10].fill(1.);
        }
        for i in [3 * 11 + 6, 3 * 11 + 7, 2 * 11 + 4] {
            raw[i] = 0.;
        }
        raw[1] = 1.;
        raw[11 * 6 + 1] = 1.;
        raw[11 * 7 + 2] = 1.;
        let c = Cleanup {
            remove_islands: 1,
            fill_holes: 2,
            ..Default::default()
        };
        let (soft, hard) = c.run(&raw, 11, 8);
        assert_eq!(soft, raw);
        assert_eq!(hard[1], 0.);
        assert_eq!(hard[3 * 11 + 6..3 * 11 + 8], [1., 1.]);
        assert_eq!(hard[2 * 11 + 4], 0.);
        assert_eq!(hard[11 * 6 + 1], 1.);
        assert_eq!(hard[11 * 7 + 2], 1.);
        let (_, tiny) = c.run(&[1., 0., 1., 1.], 4, 1);
        assert_eq!(tiny, [0., 0., 1., 1.]);
    }

    #[test]
    fn majority_precedes_signed_growth_and_respects_the_canvas() {
        let mut c = Cleanup {
            grow: 1,
            ..Default::default()
        };
        let mut dot = [0.; 25];
        dot[12] = 1.;
        let (_, cross) = c.run(&dot, 5, 5);
        assert_eq!(cross.iter().sum::<f32>(), 5.);
        c.grow = -1;
        assert_eq!(c.run(&cross, 5, 5).1, dot);
        assert_eq!(c.run(&[1.; 25], 5, 5).1, [1.; 25]);
        c.grow = 1;
        c.smooth = 1;
        assert_eq!(c.run(&dot, 5, 5).1, [0.; 25]);
    }

    #[test]
    fn guided_edge_matches_color_despite_a_one_pixel_selector_error() {
        let hard: Vec<_> = (0..21 * 9)
            .map(|i| if i % 21 <= 10 { 1. } else { 0. })
            .collect();
        let plate = RgbImage::from_fn(21, 9, |x, _| {
            if x < 10 {
                Rgb([255, 0, 0])
            } else {
                Rgb([0, 76, 0])
            }
        });
        let s = Smooth::default();
        let refined = s.run(&plate, &hard);
        assert!(refined[4 * 21 + 10] < 0.5);
        assert!(refined[4 * 21 + 9] > 0.999);
        assert_eq!(refined[0], 1.);
        assert_eq!(*refined.last().unwrap(), 0.);
        let flat = s.run(&RgbImage::new(21, 9), &hard);
        assert!(flat[4 * 21 + 10] > 0.5 && flat[4 * 21 + 10] < 1.);
        assert!(flat[4 * 21 + 11] > 0. && flat[4 * 21 + 11] < 0.5);
    }

    #[test]
    fn reopen_a_connected_slit_without_cutting_an_isolated_print() {
        let hard: Vec<_> = (0..21 * 21)
            .map(|i| if i / 21 >= 4 { 1. } else { 0. })
            .collect();
        let plate = RgbImage::from_fn(21, 21, |x, y| {
            if y < 4 || (x == 10 && y <= 9) || (x == 5 && y == 8) {
                Rgb([30, 60, 220])
            } else {
                Rgb([220, 70, 30])
            }
        });
        let slit = 8 * 21 + 10;
        let mut s = Smooth {
            open_gaps: 1.,
            ..Default::default()
        };
        let refined = s.run(&plate, &hard);
        assert_eq!(refined[slit], 0.);
        assert_eq!(refined[8 * 21 + 5], 1.);
        s.radius = 1.5;
        assert_eq!(s.run(&plate, &hard)[slit], 0.5);
        s.radius = 2.;
        s.open_gaps = 0.;
        assert_eq!(s.run(&plate, &hard)[slit], 1.);
        s.open_gaps = 1.;
        s.color_threshold = 1.;
        assert_eq!(s.run(&plate, &hard)[slit], 1.);
    }

    #[test]
    fn finish_guides_then_offsets_before_output_levels() {
        let f = Finish {
            offset: [0.5, 0.],
            black: 0.5,
            white: 1.,
            gamma: 2.,
            ..Default::default()
        };
        let result = f.run(&RgbImage::new(4, 1), &[0., 0.5, 1., 0.]);
        assert_eq!(result, [0., 0., 0.5f32.sqrt(), 0.]);
        assert_eq!(
            translate(&[1., 0., 0., 1.], 2, 2, [-0.5, -1.]),
            [0.5, 0.5, 0., 0.]
        );
        let f = Finish {
            guided_radius: 8,
            offset: [0., 1.],
            ..Default::default()
        };
        assert_eq!(
            f.run(&RgbImage::new(2, 2), &[0., 0., 1., 1.]),
            [0., 0., 0.5, 0.5]
        );
    }

    #[test]
    fn gaussian_feather_is_symmetric_and_constant_safe_for_wide_kernels() {
        let mut f = Finish {
            feather: 1.,
            ..Default::default()
        };
        let mut alpha = [0.; 121];
        alpha[60] = 1.;
        let blur = f.run(&RgbImage::new(11, 11), &alpha);
        assert!((blur.iter().sum::<f32>() - 1.).abs() < 1e-5);
        assert!(blur[60] > blur[61] && blur[61] > 0.);
        assert!((blur[59] - blur[71]).abs() < 1e-6);
        for sigma in [0.01, 2., 7., 100.] {
            f.feather = sigma;
            for x in f.run(&RgbImage::new(2, 1), &[0.4; 2]) {
                assert!((x - 0.4).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn reject_invalid_options_before_processing() {
        assert!(serde_json::from_value::<Smooth>(json!({"typo":1})).is_err());
        assert!(Cleanup::default().validate().is_ok());
        assert!(Smooth::default().validate().is_ok());
        assert!(Finish::default().validate().is_ok());
        assert!(
            Cleanup {
                grow: i16::MIN,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            Cleanup {
                black: 1.,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            Smooth {
                open_gaps: 1.1,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            Finish {
                offset: [0., f32::NAN],
                ..Default::default()
            }
            .validate()
            .is_err()
        );
    }
}
