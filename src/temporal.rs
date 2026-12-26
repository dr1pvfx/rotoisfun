//! Streaming review of the rendered channel. Retain three 8-bit alpha planes
//! for local comparisons and two more frames of moments for motion history.
use rayon::prelude::*;
use serde_json::{Value, json};

const TILE: usize = 16;
const POSITION: f64 = 0.65; // pixels
const FLICKER: f64 = 0.02; // fraction of neighboring area
const EDGE: f64 = 2.; // equivalent opaque pixels in one tile

#[derive(Default)]
struct Frame {
    number: i32,
    area: f64,
    center: [f64; 2],
    alpha: Vec<u8>,
    issue: Option<&'static str>,
    presence: Option<&'static str>,
    offset: [f64; 2],
    jitter: bool,
    flicker: f64,
    edge: (f64, usize, usize),
}

impl Frame {
    fn new(number: i32, width: usize, plane: &[f32], prev: Option<&Frame>) -> Self {
        let mut alpha = vec![0; plane.len()];
        // Accumulate rows in a fixed order so that thread count cannot
        // change a centroid right on a half-pixel rounding boundary.
        let rows: Vec<_> = plane
            .par_chunks(width)
            .zip(alpha.par_chunks_mut(width))
            .map(|(src, dst)| {
                let (mut area, mut mx) = (0., 0.);
                for (x, (&a, sample)) in src.iter().zip(dst).enumerate() {
                    *sample = (a * 255. + 0.5) as u8;
                    area += a as f64;
                    mx += a as f64 * x as f64;
                }
                (area, mx)
            })
            .collect();
        let (mut area, mut x, mut y) = (0., 0., 0.);
        for (row, (a, mx)) in rows.into_iter().enumerate() {
            area += a;
            x += mx;
            y += a * row as f64;
        }
        let issue = if area == 0. {
            Some("empty")
        } else if area == plane.len() as f64 {
            Some("full")
        } else if prev.is_some_and(|p| p.area > 0. && (area - p.area).abs() > 0.25 * p.area) {
            Some("area change >25%")
        } else {
            None
        };
        let center = if area > 0. {
            [x / area, y / area]
        } else {
            [0.; 2]
        };
        Self {
            number,
            area,
            center,
            alpha,
            issue,
            ..Self::default()
        }
    }
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn local_reversal(width: usize, a: &Frame, b: &Frame, c: &Frame) -> (f64, usize, usize) {
    // Align both neighbors to B by whole pixels. A fractional remainder can
    // change coverage by up to the non-overlapping part of the pixel footprint.
    // Discount that plus a small allowance for scanline AA and quantization.
    let align = |f: &Frame| {
        let shift = sub(f.center, b.center);
        let [dx, dy] = shift.map(|v| v.round() as isize);
        let overlap = shift.map(|v| 1. - (v - v.round()).abs());
        let noise = ((1.06 - overlap[0] * overlap[1]) * 255.).ceil() as i32;
        (dx, dy, noise)
    };
    let (ax, ay, an) = align(a);
    let (cx, cy, cn) = align(c);
    // Compare only pixels in frame on all three poses.
    let x0 = -ax.min(cx).min(0);
    let y0 = -ay.min(cy).min(0);
    let x1 = width as isize - ax.max(cx).max(0);
    let y1 = (b.alpha.len() / width) as isize - ay.max(cy).max(0);
    if x0 >= x1 || y0 >= y1 {
        return (0., 0, 0);
    }
    let (score, x, y) = (y0 as usize..y1 as usize)
        .into_par_iter()
        .step_by(TILE)
        .map(|top| {
            let mut peak = (0, 0, 0);
            for left in (x0 as usize..x1 as usize).step_by(TILE) {
                let count = TILE.min(x1 as usize - left);
                let mut sum = 0;
                for y in top..(top + TILE).min(y1 as usize) {
                    let samples = |dx: isize, dy: isize| {
                        (y as isize + dy) as usize * width + (left as isize + dx) as usize
                    };
                    let i = samples(ax, ay);
                    let j = samples(0, 0);
                    let k = samples(cx, cy);
                    let before = &a.alpha[i..i + count];
                    let middle = &b.alpha[j..j + count];
                    let after = &c.alpha[k..k + count];
                    if before == middle || after == middle {
                        continue;
                    }
                    for n in 0..count {
                        // Only the part of the change that immediately reverses
                        // counts. A monotonic dissolve scores zero.
                        let u = middle[n] as i32 - before[n] as i32;
                        let v = middle[n] as i32 - after[n] as i32;
                        if u * v > 0 {
                            sum += (u.abs() - an).min(v.abs() - cn).max(0);
                        }
                    }
                }
                // A fixed component (e.g. a pole in a moving character's
                // holdout) should not inherit the rest of the matte's pan.
                // Require a genuine change in the original tile as well.
                if sum > 0 && (ax != 0 || ay != 0 || cx != 0 || cy != 0) {
                    let unchanged = (top..(top + TILE).min(y1 as usize)).all(|y| {
                        let start = y * width + left;
                        let range = start..start + count;
                        a.alpha[range.clone()] == b.alpha[range.clone()]
                            && c.alpha[range.clone()] == b.alpha[range]
                    });
                    if unchanged {
                        continue;
                    }
                }
                peak = peak.max((sum, left, top));
            }
            peak
        })
        .max()
        .unwrap_or_default();
    (score as f64 / 255., x, y)
}

#[derive(Default)]
pub struct Scan {
    pending: Vec<Frame>,
    first_flags: Vec<Value>,
    flags: usize,
    checked: usize,
    temporal: usize,
    first_temporal: Option<(i32, &'static str)>,
}

impl Scan {
    pub fn push(&mut self, number: i32, width: usize, plane: &[f32]) -> f64 {
        let frame = Frame::new(number, width, plane, self.pending.last());
        let area = frame.area;
        self.pending.push(frame);
        let n = self.pending.len();
        if let [.., a, b, c] = &mut self.pending[..] {
            self.checked += 1;
            if a.area > 0. && b.area == 0. && c.area > 0. {
                b.presence = Some("single-frame dropout");
            } else if a.area == 0. && b.area > 0. && c.area == 0. {
                b.presence = Some("single-frame flash");
            } else if a.area.min(b.area).min(c.area) > 0. {
                let u = sub(b.center, a.center);
                let v = sub(c.center, b.center);
                b.offset = sub(u, v).map(|d| d / 2.);
                // Strong direction reversal with appreciable travel on both sides.
                let distance = dot(u, u).min(dot(v, v));
                b.jitter = distance >= POSITION * POSITION
                    && dot(u, v) < -0.5 * (dot(u, u) * dot(v, v)).sqrt();
                let pulse = (b.area - a.area).abs().min((b.area - c.area).abs());
                if (b.area - a.area) * (b.area - c.area) > 0. && pulse >= 1. {
                    b.flicker = pulse / ((a.area + c.area) / 2.);
                }
                b.edge = local_reversal(width, a, b, c);
            }
            a.alpha = Vec::new();
        }
        if n == 5 {
            // An isolated bad position during a fast pan may never reverse
            // direction. It still leaves opposite acceleration on both flanks.
            let p = &mut self.pending;
            let peak = p[2].offset;
            let squared = dot(peak, peak);
            if squared >= POSITION * POSITION
                && [1, 3]
                    .iter()
                    .all(|&i| dot(peak, p[i].offset) < -0.15 * squared)
            {
                p[2].jitter = true;
            }
            self.flush();
        }
        area
    }

    fn flush(&mut self) {
        let f = self.pending.remove(0);
        let flicker = f.flicker >= FLICKER;
        let edge = f.edge.0 >= EDGE;
        let temporal = [
            f.presence,
            f.jitter.then_some("position jitter"),
            flicker.then_some("coverage flicker"),
            edge.then_some("local alpha reversal"),
        ];
        if let Some(reason) = temporal.iter().flatten().next() {
            self.temporal += 1;
            self.first_temporal.get_or_insert((f.number, reason));
        } else if f.issue.is_none() {
            return;
        }
        self.flags += 1;
        if self.first_flags.len() >= 100 {
            return;
        }
        let reasons: Vec<_> = f
            .issue
            .into_iter()
            .chain(temporal.into_iter().flatten())
            .collect();
        let mut report = json!({"frame":f.number,"coverage_pixels":f.area});
        if f.jitter {
            report["centroid_offset_px"] = json!(f.offset);
        }
        if flicker {
            report["coverage_reversal_fraction"] = json!(f.flicker);
        }
        if edge {
            report["reversal_pixels"] = json!(f.edge.0);
            report["tile_origin"] = json!([f.edge.1, f.edge.2]);
        }
        report["reason"] = json!(reasons.join(", "));
        self.first_flags.push(report);
    }

    fn drain(&mut self) {
        while !self.pending.is_empty() {
            self.flush();
        }
    }

    /// Catch confirmed problems early in a long render. The last two
    /// frames can still carry a three-frame event when the range ends.
    pub fn check(&mut self, channel: &str, last: bool) -> anyhow::Result<()> {
        if last {
            self.drain();
        }
        if let Some((frame, reason)) = self.first_temporal {
            anyhow::bail!(
                "temporal QC flagged {channel} at frame {frame} ({reason}). Run qc on this channel and review adjacent frames. No output published."
            );
        }
        Ok(())
    }

    pub fn finish(mut self) -> Value {
        self.drain();
        json!({
            "flag_count": self.flags,
            "first_flags": self.first_flags,
            "temporal": {
                "checked_windows": self.checked,
                "flag_count": self.temporal,
                "first_flag": self.first_temporal.map(|(frame,reason)| json!({"frame":frame,"reason":reason})),
                "thresholds": {
                    "position_px": POSITION,
                    "coverage_fraction": FLICKER,
                    "tile_size": TILE,
                    "reversal_pixels": EDGE
                }
            }
        })
    }
}
