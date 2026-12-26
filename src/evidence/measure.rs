//! Bidirectional patch tracking is separate from the LK stabilization pass.
//! The field is solved once per neighbor and shared by both alpha versions.
use super::*;

const LARGE: f32 = 0.20;
const STRONG: f32 = 0.80;

#[derive(Default)]
pub(super) struct Scores {
    pub matched: u64,
    pub strong: u64,
    pub high: [u64; 2],
    err: [f64; 2],
    weight: f64,
}

impl Scores {
    fn push(&mut self, here: V, left: Sample, right: Sample) {
        let w = left.weight * right.weight;
        self.matched += 1;
        self.strong += u64::from(w > STRONG);
        self.weight += f64::from(w);
        for (i, v) in here.into_iter().enumerate() {
            let e = (v - 0.5 * (left.alpha[i] + right.alpha[i])).abs();
            self.err[i] += f64::from(w * e);
            self.high[i] += u64::from(w > STRONG && e > LARGE);
        }
    }

    pub fn add(&mut self, other: &Self) {
        self.matched += other.matched;
        self.strong += other.strong;
        self.weight += other.weight;
        for i in 0..2 {
            self.err[i] += other.err[i];
            self.high[i] += other.high[i];
        }
    }

    pub fn report(&self, pixels: u64) -> Value {
        let mean = |i: usize| (self.weight > 0.).then(|| self.err[i] / self.weight);
        json!({
            "matched_pixels":self.matched, "strong_pixels":self.strong,
            "coverage":(pixels>0).then(|| self.matched as f64 / pixels as f64),
            "before_high":self.high[0],"after_high":self.high[1],
            "before_mae":mean(0),"after_mae":mean(1)
        })
    }
}

#[derive(Clone, Copy)]
struct Sample {
    alpha: V,
    weight: f32,
}

// Both versions use one coordinate and one plate residual. Never substitute
// a zero displacement or clamp an out-of-frame track to the border.
fn sample(other: &Frame, [x, y]: V, rgb: [u8; 3]) -> Option<Sample> {
    let (w, h) = other.plate.dimensions();
    if x < 0. || y < 0. || x > (w - 1) as f32 || y > (h - 1) as f32 {
        return None;
    }
    let i = y as usize * w as usize + x as usize;
    let dx = usize::from(x.fract() > 0.);
    let dy = usize::from(y.fract() > 0.) * w as usize;
    let (u, v) = (x.fract(), y.fract());
    let mut color = [0.; 3];
    let mut alpha = [0.; 2];
    for (j, p) in [
        (i, (1. - u) * (1. - v)),
        (i + dx, u * (1. - v)),
        (i + dy, (1. - u) * v),
        (i + dx + dy, u * v),
    ] {
        for (k, c) in color.iter_mut().enumerate() {
            *c += other.plate.as_raw()[j * 3 + k] as f32 * p;
        }
        for (k, a) in alpha.iter_mut().enumerate() {
            *a += other.planes[j][k] as f32 * p;
        }
    }
    let err = rgb
        .into_iter()
        .zip(color)
        .map(|(r, s)| (r as f32 - s).abs())
        .fold(0., f32::max);
    let weight = ((16. - err) / 12.).min(1.);
    (weight > 0.).then_some(Sample {
        alpha: alpha.map(|v| v / 65535.),
        weight,
    })
}

// Native patch flow uses a 6-pixel lattice internally. Query each half
// cell in the analysis image, then check every full-resolution pixel.
// The reduction caps the search cost for long, large shots.
pub(super) fn window(a: &Frame, b: &Frame, c: &Frame, search: u32) -> Result<Scores> {
    let (w, h) = b.plate.dimensions();
    let (tw, th) = b.analysis().dimensions();
    let scale = [w as f32 / tw as f32, h as f32 / th as f32];
    let step = b.step;
    let block = 3 * step;
    let cols = w.div_ceil(block);
    let rows = h.div_ceil(block);
    let mut points = Vec::with_capacity((rows * cols) as usize);
    for y in 0..rows {
        for x in 0..cols {
            let center =
                |i: u32, size: u32| (i * block + (size - i * block).min(block) / 2) as f32 + 0.5;
            points.push([center(x, w) / scale[0], center(y, h) / scale[1]]);
        }
    }
    let track = |f: &Frame| {
        let hits = dense::track(b.analysis(), f.analysis(), &points, search.div_ceil(step))?;
        let shifts = hits
            .into_iter()
            .zip(&points)
            .map(|(hit, p)| {
                let [dx, dy] = crate::model::minus(hit?, *p);
                let d = [dx * scale[0], dy * scale[1]];
                (d[0].abs().max(d[1].abs()) <= search as f32 + 0.001).then_some(d)
            })
            .collect::<Vec<_>>();
        Ok::<_, anyhow::Error>(shifts)
    };
    let (left, right) = rayon::join(|| track(a), || track(c));
    let (left, right) = (left?, right?);
    let parts: Vec<_> = (0..rows)
        .into_par_iter()
        .map(|row| {
            let mut scores = Scores::default();
            for col in 0..cols {
                let id = (row * cols + col) as usize;
                let (Some(l), Some(r)) = (left[id], right[id]) else {
                    continue;
                };
                for y in row * block..((row + 1) * block).min(h) {
                    for x in col * block..((col + 1) * block).min(w) {
                        let source = b.plate.get_pixel(x, y).0;
                        let to = |[dx, dy]: V| [x as f32 + dx, y as f32 + dy];
                        let Some(prev) = sample(a, to(l), source) else {
                            continue;
                        };
                        let Some(next) = sample(c, to(r), source) else {
                            continue;
                        };
                        scores.push(b.values((y * w + x) as usize), prev, next);
                    }
                }
            }
            scores
        })
        .collect();
    let mut total = Scores::default();
    for row in parts {
        total.add(&row);
    }
    Ok(total)
}

#[derive(Default)]
struct Neighbor {
    motion: Vec<f32>,
    aligned: [f64; 2],
    fixed: [f64; 2],
}

impl Neighbor {
    fn push(&mut self, center: V, fixed: V, s: Sample, dist: f32) {
        self.motion.push(dist);
        for k in 0..2 {
            self.aligned[k] += f64::from((s.alpha[k] - center[k]).abs());
            self.fixed[k] += f64::from((fixed[k] - center[k]).abs());
        }
    }

    fn report(mut self, n: i32) -> Value {
        let count = self.motion.len();
        let median = (count > 0).then(|| {
            self.motion.sort_unstable_by(f32::total_cmp);
            (self.motion[count / 2] + self.motion[(count - 1) / 2]) * 0.5
        });
        let mean = |k: usize| {
            (count > 0).then(|| {
                json!({
                    "fixed_mae":self.fixed[k]/count as f64,
                    "aligned_mae":self.aligned[k]/count as f64
                })
            })
        };
        json!({"frame":n,"matched_edges":count,"median_motion_px":median,
            "before":mean(0),"after":mean(1)})
    }
}

// Directly solve center→neighbor, including the second neighbors. Chaining
// two first-order estimates would propagate an occlusion into the verdict.
pub(super) fn tile(
    b: &Frame,
    others: &[&Frame],
    [_, x, y]: [i32; 3],
    search: u32,
) -> Result<Value> {
    let w = b.plate.width() as i32;
    let h = b.plate.height() as i32;
    let bounds = |r: i32| {
        [
            (x + 8 - r).max(0),
            (y + 8 - r).max(0),
            (x + 8 + r).min(w),
            (y + 8 + r).min(h),
        ]
    };
    let [x0, y0, x1, y1] = bounds(32);
    let mut points = vec![];
    for v in y0..y1 {
        for u in x0..x1 {
            points.push([u as f32 + 0.5, v as f32 + 0.5]);
        }
    }
    let hits = others
        .iter()
        .map(|f| {
            dense::track(
                &b.plate,
                &f.plate,
                &points,
                search * b.number.abs_diff(f.number),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let measure = |[xmin, ymin, xmax, ymax]: [i32; 4]| {
        let mut scores = Scores::default();
        let mut neighbors: [Neighbor; 4] = std::array::from_fn(|_| Neighbor::default());
        let mut complete = 0;
        let mut outliers = [0; 2];
        let mut edges = 0;
        for v in ymin..ymax {
            for u in xmin..xmax {
                let idx = (v * w + u) as usize;
                let i = ((v - y0) * (x1 - x0) + u - x0) as usize;
                let here = b.values(idx);
                let rgb = b.plate.get_pixel(u as u32, v as u32).0;
                // Both mattes use the exact same support, including thin
                // detail present in only one version of the edge.
                let edge = here.iter().any(|a| (0.03..0.97).contains(a));
                edges += usize::from(edge);
                let mut all = [None; 4];
                for (j, other) in others.iter().enumerate() {
                    let Some([px, py]) = hits[j][i] else { continue };
                    let Some(s) = sample(other, [px - 0.5, py - 0.5], rgb) else {
                        continue;
                    };
                    all[j] = Some(s);
                    if edge {
                        let dist = (px - points[i][0]).hypot(py - points[i][1]);
                        neighbors[j].push(here, other.values(idx), s, dist);
                    }
                }
                // First two neighbors are always the immediate pair.
                if let [Some(a), Some(c), ..] = all {
                    scores.push(here, a, c);
                }
                if let [Some(a), Some(c), Some(d), Some(e)] = all {
                    complete += 1;
                    for k in 0..2 {
                        let mut alphas = [a.alpha[k], c.alpha[k], d.alpha[k], e.alpha[k]];
                        alphas.sort_unstable_by(f32::total_cmp);
                        if (here[k] - (alphas[1] + alphas[2]) * 0.5).abs() > LARGE {
                            outliers[k] += 1;
                        }
                    }
                }
            }
        }
        let pixels = ((xmax - xmin) * (ymax - ymin)) as u64;
        let mut result = scores.report(pixels);
        result["crop"] = json!([xmin, ymin, xmax - xmin, ymax - ymin]);
        result["edge_pixels"] = json!(edges);
        result["neighbors"] = json!(
            neighbors
                .into_iter()
                .zip(others)
                .map(|(nb, f)| nb.report(f.number))
                .collect::<Vec<_>>()
        );
        result["four_neighbor_pixels"] = json!(complete);
        result["four_neighbor_outliers"] =
            json!((complete > 0).then(|| json!({"before":outliers[0],"after":outliers[1]})));
        result
    };
    Ok(
        json!({"frame":b.number,"tile_origin":[x,y],"tile":measure(bounds(8)), "context":measure(bounds(32))}),
    )
}
