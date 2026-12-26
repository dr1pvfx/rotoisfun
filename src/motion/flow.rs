//! Sparse pyramidal Lucas–Kanade flow. All public coordinates and search
//! radii are in original plate pixels. A single context serves every spline
//! on the current frame pair, including repeated passes with new predictions.

use crate::model::V;
use anyhow::{Result, ensure};
use image::{GrayImage, RgbImage, imageops};
use optical_flow_lk::{
    DEFAULT_FB_THRESHOLD, DetectorContext, Grid, TrackOptions, TrackParams, TrackResult,
    TrackStatus, TrackerContext,
};
use rayon::prelude::*;

const WORK_PIXELS: u32 = 2048 * 1152;
const DETECTOR_PIXELS: u32 = 512 * 512;

#[derive(Debug, Clone, Copy)]
pub struct Hit {
    pub pos: V,
    /// Mean absolute photometric residual in 8-bit luma values.
    pub error: f32,
}

#[derive(Default)]
pub struct Flow {
    tracker: TrackerContext,
    detector: DetectorContext,
    gray: GrayImage,
    size: Option<(u32, u32)>,
    step: u32,
    ready: bool,
}

impl Flow {
    /// Reuse the last pyramid and its gradients as the new source frame.
    pub fn advance(&mut self, rgb: &RgbImage, search: u32) -> Result<()> {
        let (w, h) = rgb.dimensions();
        ensure!((1..=512).contains(&search), "search must be 1..=512");
        ensure!(
            (1..=32768).contains(&w) && (1..=32768).contains(&h),
            "invalid plate size"
        );
        ensure!(
            self.size.is_none_or(|size| size == (w, h)),
            "plate dimensions changed during tracking"
        );
        // Use complete square blocks so the scale and pixel centers are exact
        // even on odd frames. Only a sub-block strip at the far edges is lost.
        let step = (f64::from(w * h) / f64::from(WORK_PIXELS)).sqrt().ceil() as u32;
        if self.size.is_none() {
            self.gray = GrayImage::new(w / step, h / step);
        }
        luma(rgb, &mut self.gray, step as usize);
        let mut levels = 1;
        // Keep a small base pyramid for fast detection on large regions.
        // Add coarse levels until the target motion is about four pixels.
        while ((w.min(h) / step) >> levels) >= 16
            && (levels < 3 || search > ((4 * step) << (levels - 1)))
        {
            levels += 1;
        }
        self.tracker.advance(&self.gray, levels);
        self.step = step;
        self.ready = self.size.replace((w, h)).is_some();
        Ok(())
    }

    /// Grid-distributed Shi–Tomasi corners on the previous frame. For large
    /// bounding boxes detect on a cached lower level, then track at level 0.
    pub fn corners(&mut self, rect: [f32; 4], limit: usize) -> Vec<V> {
        if !self.ready || limit == 0 || !rect.iter().all(|v| v.is_finite()) {
            return Vec::new();
        }
        let pyramid = self.tracker.prev_pyramid();
        let [left, top, right, bottom] = rect;
        let mut scale = self.step as f32;
        let mut image = &pyramid[0];
        for next in &pyramid[1..] {
            let w = (right / scale).min(image.width() as f32) - left.max(0.0) / scale;
            let h = (bottom / scale).min(image.height() as f32) - top.max(0.0) / scale;
            if w * h <= DETECTOR_PIXELS as f32 || w.min(h) < 48.0 {
                break;
            }
            image = next;
            scale *= 2.0;
        }
        let x = (left / scale).floor() as u32;
        let y = (top / scale).floor() as u32;
        let w = ((right / scale).ceil() as u32)
            .min(image.width())
            .saturating_sub(x);
        let h = ((bottom / scale).ceil() as u32)
            .min(image.height())
            .saturating_sub(y);
        if w < 5 || h < 5 {
            return Vec::new();
        }
        let crop = imageops::crop_imm(image, x, y, w, h).to_image();
        let budget = limit.min((w * h) as usize) as u32;
        let cells = budget.div_ceil(4);
        let cols = ((cells as f32 * w as f32 / h as f32).sqrt().round() as u32).clamp(1, cells);
        let rows = cells.div_ceil(cols);
        let grid = Grid {
            cols,
            rows,
            max_per_cell: budget.div_ceil(cols * rows),
        };
        let spacing = (0.4 * ((w * h) as f32 / budget as f32).sqrt()).clamp(3.0, 20.0) as u32;
        self.detector
            .detect_grid(&crop, grid, 0.01, spacing, &[])
            .iter()
            .map(|c| {
                [
                    ((x + c.x) as f32 + 0.5) * scale,
                    ((y + c.y) as f32 + 0.5) * scale,
                ]
            })
            .filter(|&[px, py]| px >= left && px < right && py >= top && py < bottom)
            .take(limit)
            .collect()
    }

    /// Guesses are absolute target positions. Every failure keeps its slot,
    /// so correspondences remain aligned with spline vertices and handles.
    pub fn track(&mut self, points: &[V], guesses: Option<&[V]>, search: u32) -> Vec<Option<Hit>> {
        if !self.ready
            || points.is_empty()
            || !(1..=512).contains(&search)
            || guesses.is_some_and(|g| g.len() != points.len())
        {
            return vec![None; points.len()];
        }
        let scale = self.step as f32;
        let (width, height) = self.size.unwrap_or_default();
        let inside =
            |[x, y]: V| (0.0..width as f32).contains(&x) && (0.0..height as f32).contains(&y);
        // The LK library puts the center of the first pixel at (0, 0).
        // Keep invalid inputs out of its coordinate arithmetic. A negative
        // sentinel has no valid sampling window at any pyramid level.
        let convert = |points: &[V]| {
            points
                .iter()
                .map(|&p| {
                    if inside(p) {
                        (p[0] / scale - 0.5, p[1] / scale - 0.5)
                    } else {
                        (-1.0, -1.0)
                    }
                })
                .collect::<Vec<_>>()
        };
        let source = convert(points);
        let predicted = guesses.map(convert);
        let params = TrackParams {
            window_size: match self.gray.width().min(self.gray.height()) {
                0..=31 => 5,
                32..=79 => 9,
                80..=159 => 13,
                _ => 17,
            },
            max_iterations: 30,
            // Minimum squared gradient in the less textured direction.
            min_eigen_threshold: 0.25,
        };
        // Predicted positions come from a fitted transform. Refine them
        // locally so a coarse patch cannot pull them onto the background.
        // The reverse pass always starts at the known source.
        let start = if guesses.is_some() {
            1
        } else {
            search.div_ceil(4 * self.step).next_power_of_two().ilog2() as usize
        };
        let options = TrackOptions::new()
            .with_start_level(start)
            .with_fb_levels(2);
        let results = self.tracker.track_fb_with(
            &source,
            predicted.as_deref(),
            params,
            DEFAULT_FB_THRESHOLD,
            options,
        );
        let validate = |i: usize, r: &TrackResult| {
            let [x, y] = points[i];
            let pos = [(r.pos.0 + 0.5) * scale, (r.pos.1 + 0.5) * scale];
            let valid = r.status == TrackStatus::Tracked
                && inside([x, y])
                && inside(pos)
                && guesses.is_none_or(|g| inside(g[i]))
                && r.error <= 24.0
                && (pos[0] - x).abs() <= search as f32
                && (pos[1] - y).abs() <= search as f32;
            valid.then_some(Hit {
                pos,
                error: r.error,
            })
        };
        let mut hits = Vec::with_capacity(points.len());
        let mut retry = Vec::new();
        let mut seeds = Vec::new();
        for (i, r) in results.iter().enumerate() {
            let hit = validate(i, r);
            // A repeated pattern can give a reversible but wrong jump at a
            // coarse level. Recheck only losses, poor fits and large jumps
            // with a nontrivial residual. Never replace a supplied prior.
            if start > 1
                && r.status != TrackStatus::LowTexture
                && hit.is_none_or(|h| {
                    h.error > 8.0
                        || (h.error > 2.0
                            && (r.pos.0 - source[i].0).hypot(r.pos.1 - source[i].1) > 6.0)
                })
            {
                retry.push(i);
                seeds.push(source[i]);
            }
            hits.push(hit);
        }
        if !retry.is_empty() {
            let fine = self.tracker.track_fb_with(
                &seeds,
                None,
                params,
                DEFAULT_FB_THRESHOLD,
                options.with_start_level(1),
            );
            for (i, r) in retry.into_iter().zip(fine) {
                if let Some(alt) = validate(i, r)
                    && hits[i].is_none_or(|old| alt.error < old.error * 0.6)
                {
                    hits[i] = Some(alt);
                }
            }
        }
        hits
    }
}

/// Fuse RGB conversion with anti-aliased integer reduction to avoid a
/// full-resolution grayscale allocation on 4K and larger plates.
fn luma(rgb: &RgbImage, gray: &mut GrayImage, step: usize) {
    let weighted =
        |p: &[u8; 3]| 77 * u32::from(p[0]) + 150 * u32::from(p[1]) + 29 * u32::from(p[2]);
    let stride = rgb.width() as usize;
    let (src, _) = rgb.as_raw().as_chunks::<3>();
    let width = gray.width() as usize;
    let reduce = |step: usize, rows: &[[u8; 3]], row: &mut [u8]| {
        let divisor = (step * step * 256) as u32;
        for (x, dst) in row.iter_mut().enumerate() {
            let mut sum = 0;
            for dy in 0..step {
                let start = dy * stride + x * step;
                for p in &rows[start..][..step] {
                    sum += weighted(p);
                }
            }
            *dst = ((sum + divisor / 2) / divisor) as u8;
        }
    };
    gray.par_chunks_mut(width)
        .with_min_len(16)
        .enumerate()
        .for_each(|(y, row)| {
            let rows = &src[y * stride * step..][..stride * step];
            // Give the compiler constant loop bounds for UHD and 8K.
            match step {
                1 => {
                    for (dst, p) in row.iter_mut().zip(rows) {
                        *dst = ((weighted(p) + 128) >> 8) as u8;
                    }
                }
                2 => reduce(2, rows, row),
                4 => reduce(4, rows, row),
                _ => reduce(step, rows, row),
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn texture(w: u32, h: u32, dx: f32, dy: f32) -> RgbImage {
        RgbImage::from_fn(w, h, |x, y| {
            let (x, y) = (x as f32 - dx, y as f32 - dy);
            let v = 125.0
                + 46.0 * (x * 0.39).sin()
                + 41.0 * (y * 0.51).cos()
                + 34.0 * (0.25 * x + 0.31 * y).sin();
            Rgb([v as u8; 3])
        })
    }

    #[test]
    fn wide_search_resists_coarse_aliases_on_repeated_texture() {
        let mut flow = Flow::default();
        let mut points = [[96., 72.], [126., 78.]];
        for f in 1..=4 {
            let image = RgbImage::from_fn(192, 144, |x, y| {
                let x = x as f32 - 3. * f as f32;
                let y = y as f32 + f as f32;
                let v = 125.
                    + 45. * (x * 0.52 + y * 0.08).sin()
                    + 38. * (y * 0.45 - x * 0.13).cos()
                    + 30. * (y * 0.21 + x * 0.14).sin();
                Rgb([v as u8; 3])
            });
            flow.advance(&image, 32).unwrap();
            if f == 1 {
                continue;
            }
            let hits = flow.track(&points, None, 32);
            for (p, hit) in points.iter_mut().zip(hits) {
                let hit = hit.unwrap();
                assert!(
                    (hit.pos[0] - p[0] - 3.).hypot(hit.pos[1] - p[1] + 1.) < 0.1,
                    "frame {f}, from {p:?} to {hit:?}"
                );
                *p = hit.pos;
            }
        }
    }

    #[test]
    fn subpixel_motion_preserves_order_and_search_constraint() {
        let mut f = Flow::default();
        let points = [[0.5, 0.5], [28.5, 29.5], [f32::NAN, 4.0], [42.0, 37.0]];
        f.advance(&texture(72, 56, 0.0, 0.0), 8).unwrap();
        assert!(f.track(&points, None, 8).iter().all(Option::is_none));
        f.advance(&texture(72, 56, 2.25, -1.5), 8).unwrap();
        let hits = f.track(&points, None, 8);
        assert!(hits[0].is_none() && hits[2].is_none());
        for i in [1, 3] {
            let hit = hits[i].unwrap();
            assert!((hit.pos[0] - points[i][0] - 2.25).abs() < 0.1);
            assert!((hit.pos[1] - points[i][1] + 1.5).abs() < 0.1);
            assert!(hit.error < 3.0);
        }
        assert!(f.track(&points, None, 2).iter().all(Option::is_none));
    }

    #[test]
    fn out_of_plate_sources_and_predictions_never_produce_hits() {
        let mut f = Flow::default();
        let frame = texture(96, 64, 0.0, 0.0);
        f.advance(&frame, 512).unwrap();
        f.advance(&frame, 512).unwrap();
        let bad = [
            [-0.1, 16.0],
            [96.0, 32.0],
            [24.0, 64.0],
            [f32::MAX, f32::MIN],
            [f32::NAN, 4.0],
            [19.0, f32::INFINITY],
        ];
        let good = [[41.5, 33.5]; 6];
        assert!(f.track(&bad, None, 512).iter().all(Option::is_none));
        assert!(f.track(&bad, Some(&good), 512).iter().all(Option::is_none));
        assert!(f.track(&good, Some(&bad), 512).iter().all(Option::is_none));
        assert!(f.corners([f32::MAX; 4], usize::MAX).is_empty());
        assert!(f.track(&good, None, 512).iter().all(Option::is_some));
    }

    #[test]
    fn detector_uses_previous_crop_and_rejects_occlusion() {
        let mut f = Flow::default();
        let blank = RgbImage::new(192, 128);
        f.advance(&texture(192, 128, 0.0, 0.0), 32).unwrap();
        assert!(f.advance(&RgbImage::new(193, 128), 32).is_err());
        f.advance(&blank, 32).unwrap();
        let rect = [33.7, 45.9, 137.0, 127.0];
        let pts = f.corners(rect, 24);
        assert!((12..=24).contains(&pts.len()));
        assert!(pts.iter().all(|&[x, y]| (33.7..137.0).contains(&x)
            && (45.9..127.0).contains(&y)
            && x.fract() == 0.5
            && y.fract() == 0.5));
        assert!(f.track(&pts, None, 32).iter().all(Option::is_none));
        f.advance(&blank, 32).unwrap();
        assert!(f.corners(rect, 24).is_empty());
        assert!(f.track(&pts, None, 32).iter().all(Option::is_none));
    }

    #[test]
    fn absolute_predictions_and_repeated_calls_resolve_large_displacement() {
        let mut f = Flow::default();
        f.advance(&texture(256, 96, 0.0, 0.0), 128).unwrap();
        f.advance(&texture(256, 96, 106.0, 4.0), 128).unwrap();
        let source = [[30.5, 41.5]];
        let predicted = [[135.5, 46.5]];
        assert!(f.track(&source, Some(&[]), 128)[0].is_none());
        assert!(f.track(&source, Some(&predicted), 100)[0].is_none());
        let hit = f.track(&source, Some(&predicted), 128)[0].unwrap();
        assert!((hit.pos[0] - 136.5).abs() < 0.05 && (hit.pos[1] - 45.5).abs() < 0.05);
    }

    #[test]
    fn large_odd_plate_uses_box_filtered_pixels_in_plate_space() {
        let mut f = Flow::default();
        let mut rgb = RgbImage::new(2049, 1153);
        let patch = texture(120, 120, 0.0, 0.0);
        imageops::replace(&mut rgb, &patch, 1000, 600);
        rgb.put_pixel(0, 0, Rgb([255; 3]));
        f.advance(&rgb, 32).unwrap();
        assert_eq!(f.gray.dimensions(), (1024, 576));
        assert_eq!(f.gray.get_pixel(0, 0)[0], 64);
        imageops::replace(&mut rgb, &patch, 1006, 598);
        f.advance(&rgb, 32).unwrap();
        let hit = f.track(&[[1061.0, 661.0]], Some(&[[1067.0, 659.0]]), 32)[0].unwrap();
        assert!((hit.pos[0] - 1067.0).abs() < 0.05 && (hit.pos[1] - 659.0).abs() < 0.05);
    }
}
