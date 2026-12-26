//! Sparse pyramidal template tracking for translations. The search radius is
//! per axis, in full-resolution pixels. Keep changes local until every needed
//! plate has decoded successfully. Manual keys take priority in both directions.

use crate::{
    media::plate,
    model::{Key, Project},
};
use anyhow::{Context, Result, ensure};
use image::RgbImage;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub fn track(p: &mut Project, id: &str, from: i32, to: i32, search: u32) -> Result<Value> {
    p.validate()?;
    p.range(from.min(to), from.max(to))?;
    ensure!(from != to, "tracking requires two different frames");
    ensure!(p.source.is_some(), "tracking requires a plate");
    ensure!(
        (1..=256).contains(&search),
        "search must be between 1 and 256 pixels"
    );
    let index = p
        .shapes
        .iter()
        .position(|s| s.id == id)
        .with_context(|| format!("unknown spline {id:?}"))?;
    let shape = &p.shapes[index];
    let mut key = shape
        .at(f64::from(from))
        .context("shape inactive at start")?;
    ensure!(shape.at(f64::from(to)).is_some(), "shape inactive at end");

    let step = (to - from).signum();
    let mut frame = from;
    let mut reverse = crate::media::ReverseFrames::default();
    let mut decode = |f| {
        if step < 0 {
            reverse.get(p, f, to)
        } else {
            plate(p, f)
        }
    };
    let mut src = decode(from)?;
    let mut generated = BTreeMap::new();
    let mut scores = Vec::new();
    let mut anchors = Vec::new();
    let mut low_confidence = Vec::new();
    let mut stopped = Value::Null;
    while frame != to {
        let next = frame + step;
        let dst = decode(next)?;
        if let Some(anchor) = shape.keys.get(&next) {
            key = anchor.clone();
            anchors.push(next);
        } else {
            let Some(m) = estimate(&src, &dst, &key, search as i32) else {
                stopped =
                    json!({"frame":next, "reason":"insufficient texture or overlap","score":null});
                low_confidence.push(next);
                break;
            };
            if m.score < 0.5 || m.margin < 0.001 {
                let reason = if m.score < 0.5 {
                    "weak match"
                } else {
                    "ambiguous match"
                };
                stopped = json!({"frame":next,"reason":reason,"score":rounded(m.score)});
                low_confidence.push(next);
                break;
            }
            if m.score < 0.8 || m.margin < 0.025 || m.dx.abs().max(m.dy.abs()) >= search as f32 {
                low_confidence.push(next);
            }
            if frame == from && !shape.keys.contains_key(&from) {
                generated.insert(from, key.clone());
            }
            for point in &mut key.points {
                point.p[0] += m.dx;
                point.p[1] += m.dy;
                ensure!(
                    point.p.iter().all(|v| v.abs() <= 1_000_000.0),
                    "tracking exceeds coordinate limits"
                );
            }
            key.hold = false;
            generated.insert(next, key.clone());
            scores.push(json!({"frame":next,"dx":rounded(m.dx),"dy":rounded(m.dy),"score":rounded(m.score)}));
        }
        frame = next;
        src = dst;
    }
    let written = generated.len();
    p.shapes[index].keys.extend(generated);
    Ok(json!({
        "id":id, "from":from, "to":to, "reached":frame, "written":written,
        "anchors":anchors,"low_confidence":low_confidence,"stopped":stopped,"scores":scores,
    }))
}

fn rounded(v: f32) -> f64 {
    (f64::from(v) * 1000.0).round() / 1000.0
}

struct Plane {
    width: i32,
    height: i32,
    data: Vec<u8>,
}

impl Plane {
    fn crop(image: &RgbImage, [left, top, right, bottom]: [i32; 4]) -> Self {
        let width = right - left;
        let height = bottom - top;
        let stride = image.width() as usize * 3;
        let mut data = vec![0; (width * height) as usize];
        data.par_chunks_mut(width as usize)
            .enumerate()
            .for_each(|(y, row)| {
                let start = (y + top as usize) * stride + left as usize * 3;
                for (dst, pixel) in row.iter_mut().zip(image.as_raw()[start..].chunks_exact(3)) {
                    *dst = ((77 * pixel[0] as u32
                        + 150 * pixel[1] as u32
                        + 29 * pixel[2] as u32
                        + 128)
                        >> 8) as u8;
                }
            });
        Self {
            width,
            height,
            data,
        }
    }

    fn half(&self) -> Self {
        let width = self.width / 2;
        let height = self.height / 2;
        let mut data = vec![0; (width * height) as usize];
        data.par_chunks_mut(width as usize)
            .enumerate()
            .for_each(|(y, row)| {
                let stride = self.width as usize;
                let source = &self.data[2 * y * stride..];
                for (x, pixel) in row.iter_mut().enumerate() {
                    let j = 2 * x;
                    *pixel = ((source[j] as u32
                        + source[j + 1] as u32
                        + source[j + stride] as u32
                        + source[j + stride + 1] as u32
                        + 2)
                        >> 2) as u8;
                }
            });
        Self {
            width,
            height,
            data,
        }
    }

    fn at(&self, x: i32, y: i32) -> f64 {
        self.data[(x + y * self.width) as usize] as f64
    }
}

struct Motion {
    dx: f32,
    dy: f32,
    score: f32,
    margin: f32,
}

fn estimate(src: &RgbImage, dst: &RgbImage, key: &Key, search: i32) -> Option<Motion> {
    let (mut l, mut t) = (i32::MAX, i32::MAX);
    let (mut r, mut b) = (i32::MIN, i32::MIN);
    for point in &key.points {
        l = l.min(point.p[0].floor() as i32);
        t = t.min(point.p[1].floor() as i32);
        r = r.max(point.p[0].ceil() as i32);
        b = b.max(point.p[1].ceil() as i32);
    }
    // Include a strip of background so a solid object still has trackable edges.
    let pad = ((r - l).min(b - t) / 12).clamp(2, 20);
    let w = src.width() as i32;
    let h = src.height() as i32;
    l = (l - pad).max(0);
    t = (t - pad).max(0);
    r = (r + pad).min(w);
    b = (b + pad).min(h);
    if r - l < 3 || b - t < 3 {
        return None;
    }
    let crop = [
        (l - search).max(0),
        (t - search).max(0),
        (r + search).min(w),
        (b + search).min(h),
    ];
    let bounds = [l - crop[0], t - crop[1], r - crop[0], b - crop[1]];
    let mut levels = vec![(Plane::crop(src, crop), Plane::crop(dst, crop))];
    let mut scale = 1;
    while search > 12 * scale && (r - l).min(b - t) >= 8 * scale {
        let (a, b) = levels.last()?;
        levels.push((a.half(), b.half()));
        scale *= 2;
    }
    let mut center = None;
    let mut margin = 2.0_f32;
    for (a, b) in levels.iter().rev() {
        let limit = (search + scale - 1) / scale;
        let [l, t, r, bot] = bounds.map(|i| i / scale);
        let mut samples = Vec::new();
        // Keep the work per hypothesis bounded, including at 4K.
        for y in grid(t, bot, 32) {
            for x in grid(l, r, 32) {
                samples.push((x, y, a.at(x, y)));
            }
        }
        let (cx, cy, radius) = center.map_or((0, 0, limit), |(x, y)| (x * 2, y * 2, 2));
        let xrange = (cx - radius).max(-limit)..=(cx + radius).min(limit);
        let yrange = (cy - radius).max(-limit)..=(cy + radius).min(limit);
        let candidates: Vec<_> = yrange
            .into_par_iter()
            .flat_map_iter(|dy| {
                let samples = &samples;
                xrange
                    .clone()
                    .filter_map(move |dx| Some((ncc(samples, b, dx, dy)?, dx, dy)))
            })
            .collect();
        let best = candidates.iter().max_by(|(a, x, y), (b, u, v)| {
            a.total_cmp(b)
                .then_with(|| (u * u + v * v).cmp(&(x * x + y * y)))
        });
        let Some(&(score, x, y)) = best else {
            if scale == 1 {
                return None;
            }
            center = None;
            scale /= 2;
            continue;
        };
        // Compare independent peaks, not the flanks of a smooth subpixel peak.
        let other = candidates
            .iter()
            .filter(|(_, u, v)| (u - x).abs().max((v - y).abs()) > 2)
            .map(|&(s, _, _)| s)
            .fold(-1.0_f32, f32::max);
        if center.is_none() || scale == 1 {
            margin = margin.min(score - other);
        }
        if scale == 1 {
            let refine = |u: i32, v: i32| -> f32 {
                if score > 0.99999 {
                    return 0.0;
                }
                let lookup = |dx, dy| {
                    candidates
                        .iter()
                        .find(|(_, a, b)| *a == dx && *b == dy)
                        .map(|p| p.0)
                };
                if let (Some(a), Some(b)) = (lookup(x - u, y - v), lookup(x + u, y + v)) {
                    let curvature = 2.0 * score - a - b;
                    if curvature > 1e-5 {
                        return ((b - a) * 0.5 / curvature).clamp(-0.5, 0.5);
                    }
                }
                0.0
            };
            return Some(Motion {
                dx: x as f32 + refine(1, 0),
                dy: y as f32 + refine(0, 1),
                score,
                margin,
            });
        }
        center = Some((x, y));
        scale /= 2;
    }
    None
}

fn grid(start: i32, end: i32, limit: i32) -> impl Iterator<Item = i32> {
    let n = (end - start).min(limit);
    (0..n).map(move |i| start + i * (end - start - 1) / (n - 1).max(1))
}

// Zero-mean normalized cross-correlation tolerates an exposure change. Accumulate
// only paired samples, requiring enough texture and at least 75% overlap.
fn ncc(samples: &[(i32, i32, f64)], target: &Plane, dx: i32, dy: i32) -> Option<f32> {
    let (mut n, mut sa, mut sb, mut saa, mut sbb, mut sab) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for &(x, y, a) in samples {
        let x = x + dx;
        let y = y + dy;
        if x < 0 || y < 0 || x >= target.width || y >= target.height {
            continue;
        }
        let b = target.at(x, y);
        n += 1.0;
        sa += a;
        sb += b;
        saa += a * a;
        sbb += b * b;
        sab += a * b;
    }
    let va = n * saa - sa * sa;
    let vb = n * sbb - sb * sb;
    if n < samples.len() as f64 * 0.75 || va.min(vb) < n * n {
        return None;
    }
    Some(((n * sab - sa * sb) / (va * vb).sqrt()).clamp(-1.0, 1.0) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Mode, Point, Shape};
    use image::Rgb;

    fn patch(x: f32, y: f32) -> Key {
        Key {
            points: [[x, y], [x + 24.0, y], [x + 24.0, y + 20.0], [x, y + 20.0]]
                .map(|p| Point {
                    p,
                    o: [0.5, 0.0],
                    ..Point::default()
                })
                .to_vec(),
            hold: false,
            opacity: 0.75,
            feather: 2.0,
        }
    }

    fn plate_with_patch(x: u32, y: u32, exposure: u8) -> RgbImage {
        let mut frame = RgbImage::from_pixel(160, 88, Rgb([exposure; 3]));
        for v in 0..20 {
            for u in 0..24 {
                let l = (50 + (u * 17 + v * 11) % 129) as u8 + exposure;
                frame.put_pixel(x + u, y + v, Rgb([l; 3]));
            }
        }
        frame
    }

    fn sequence(dir: &std::path::Path) -> Result<Project> {
        for f in 1..=4 {
            plate_with_patch(14 + f * 21, 30 - f * 4, 5 * f as u8)
                .save(dir.join(format!("{f}.png")))?;
        }
        let source = dir.join("#.png").display().to_string();
        let shape = Shape {
            id: "tab".into(),
            channel: "main".into(),
            mode: Mode::Add,
            enabled: true,
            start: None,
            end: None,
            keys: BTreeMap::from([(1, patch(35.0, 26.0))]),
        };
        Ok(Project {
            version: 1,
            revision: 0,
            source: Some(source),
            width: 160,
            height: 88,
            first: 1,
            last: 4,
            fps: 24.0,
            brief: String::new(),
            rasters: vec![],
            shapes: vec![shape],
        })
    }

    #[test]
    fn follows_motion_in_both_directions_preserving_handles_and_manual_keys() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut p = sequence(dir.path())?;
        let keys = &mut p.shapes[0].keys;
        keys.insert(3, patch(78.0, 18.0)); // deliberate manual one-pixel offset
        let result = track(&mut p, "tab", 1, 4, 36)?;
        assert_eq!(result["anchors"], json!([3]));
        assert_eq!(result["written"], 2, "{result}");
        let keys = &mut p.shapes[0].keys;
        assert_eq!(keys[&2].points[0].p, [56.0, 22.0]);
        assert_eq!(keys[&3].points[0].p, [78.0, 18.0]);
        assert_eq!(keys[&4].points[0].p, [99.0, 14.0]);
        assert_eq!(keys[&4].points[0].o, [0.5, 0.0]);
        assert_eq!(keys[&4].feather, 2.0);
        keys.retain(|f, _| *f == 4);
        let result = track(&mut p, "tab", 4, 1, 36)?;
        assert_eq!(result["reached"], 1, "{result}");
        assert_eq!(p.shapes[0].keys[&1].points[0].p, [36.0, 26.0]);
        Ok(())
    }

    #[test]
    fn flat_frame_stops_without_a_guessed_key_and_decode_errors_are_atomic() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut p = sequence(dir.path())?;
        std::fs::remove_file(dir.path().join("3.png"))?;
        assert!(track(&mut p, "tab", 1, 4, 36).is_err());
        assert_eq!(p.shapes[0].keys.len(), 1);
        RgbImage::new(160, 88).save(dir.path().join("3.png"))?;
        let result = track(&mut p, "tab", 1, 4, 36)?;
        assert_eq!(result["reached"], 2, "{result}");
        assert_eq!(result["low_confidence"], json!([3]));
        assert_eq!(p.shapes[0].keys.len(), 2);
        Ok(())
    }
}
