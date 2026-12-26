//! Deterministic robust fits from sparse flow, in full-resolution plate pixels.
//! Hypotheses use normalized coordinates. Score using MSAC in destination
//! pixels, then refit with all inliers. All small systems live on the stack.
use crate::model::V;

type Matrix = [[f64; 3]; 3];
type Pair = (V, V);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Model {
    Similarity,
    Affine,
    Planar,
}

#[derive(Debug, Clone)]
pub struct Fit {
    pub matrix: Matrix,
    pub inliers: Vec<usize>,
    pub rms: f32,
}

fn project(m: &Matrix, [x, y]: V) -> Option<([f64; 2], f64)> {
    let (x, y) = (x as f64, y as f64);
    let dot = |[a, b, c]: [f64; 3]| a * x + b * y + c;
    let w = dot(m[2]);
    // Include a pixel of scale near the origin in case H[2][2] is itself
    // zero up to rounding after undoing the coordinate normalization.
    let scale = m[2][0].abs() * (x.abs() + 1.) + m[2][1].abs() * (y.abs() + 1.) + m[2][2].abs();
    if !w.is_finite() || w.abs() <= 1e-10 * scale {
        return None;
    }
    Some(([dot(m[0]) / w, dot(m[1]) / w], w))
}

fn finite(p: [f64; 2]) -> Option<V> {
    let v = p.map(|x| x as f32);
    v.iter().all(|x| x.is_finite()).then_some(v)
}

impl Fit {
    pub fn map(&self, p: V) -> Option<V> {
        finite(project(&self.matrix, p)?.0)
    }

    /// The local derivative of a projective transform preserves the Bézier
    /// endpoint tangent even when perspective varies over a long handle.
    pub fn tangent(&self, p: V, [x, y]: V) -> Option<V> {
        let ([u, v], w) = project(&self.matrix, p)?;
        let d = self.matrix.map(|[a, b, _]| a * x as f64 + b * y as f64);
        finite([(d[0] - u * d[2]) / w, (d[1] - v * d[2]) / w])
    }
}

/// Center and scale each cloud independently to RMS radius sqrt(2).
struct Normalization {
    x: f64,
    y: f64,
    scale: f64,
}

impl Normalization {
    fn new(model: Model, points: impl Iterator<Item = V> + Clone, n: f64) -> Option<Self> {
        let (x, y) = points
            .clone()
            .fold((0., 0.), |(x, y), [a, b]| (x + a as f64, y + b as f64));
        let (x, y) = (x / n, y / n);
        let (mut xx, mut xy, mut yy) = (0., 0., 0.);
        for [a, b] in points {
            let (dx, dy) = (a as f64 - x, b as f64 - y);
            xx += dx * dx;
            xy += dx * dy;
            yy += dy * dy;
        }
        let energy = xx + yy;
        // A two-point baseline suffices for similarity. For the other
        // models, a line or an extremely thin strip leaves one axis unconstrained.
        if energy <= 1e-10 * n
            || (model != Model::Similarity && xx * yy - xy * xy <= 1e-6 * energy * energy)
        {
            return None;
        }
        Some(Self {
            x,
            y,
            scale: (2. * n / energy).sqrt(),
        })
    }

    fn apply(&self, [a, b]: V) -> [f64; 2] {
        [
            (a as f64 - self.x) * self.scale,
            (b as f64 - self.y) * self.scale,
        ]
    }
}

// Solve the normalized normal equations with partial pivoting. Column 8
// stores the right hand side for all three model sizes.
fn solve(mut rows: [[f64; 9]; 8], n: usize) -> Option<[f64; 8]> {
    let min_pivot = (0..n).map(|i| rows[i][i]).fold(0., f64::max) * 1e-11;
    for col in 0..n {
        let idx = (col..n).max_by(|&i, &j| rows[i][col].abs().total_cmp(&rows[j][col].abs()))?;
        rows.swap(col, idx);
        let pivot = rows[col];
        if pivot[col].abs() <= min_pivot {
            return None;
        }
        for row in &mut rows[col + 1..n] {
            let k = row[col] / pivot[col];
            for j in col + 1..=8 {
                row[j] -= k * pivot[j];
            }
        }
    }
    let mut x = [0.; 8];
    for i in (0..n).rev() {
        let row = rows[i];
        let rest: f64 = (i + 1..n).map(|j| x[j] * row[j]).sum();
        x[i] = (row[8] - rest) / row[i];
    }
    Some(x)
}

fn estimate(model: Model, pairs: &[Pair], ids: &[usize], prior: Option<&Matrix>) -> Option<Matrix> {
    let count = ids.len() as f64;
    let src = Normalization::new(model, ids.iter().map(|&i| pairs[i].0), count)?;
    let dst = Normalization::new(model, ids.iter().map(|&i| pairs[i].1), count)?;
    let n = match model {
        Model::Similarity => 4,
        Model::Affine => 6,
        Model::Planar => 8,
    };
    let mut rows = [[0.; 9]; 8];
    for &i in ids {
        let (p, q) = pairs[i];
        let [x, y] = src.apply(p);
        let [u, v] = dst.apply(q);
        // In the projective equations the algebraic residual is the true
        // image error times w. Undo this scaling on consensus refits.
        let weight = if let Some(m) = prior.filter(|_| model == Model::Planar) {
            let [a, b, c] = m[2];
            let ratio = (a * src.x + b * src.y + c) / (a * p[0] as f64 + b * p[1] as f64 + c);
            if !ratio.is_finite() || ratio <= 0. {
                return None;
            }
            ratio.clamp(0.1, 10.).powi(2)
        } else {
            1.
        };
        let mut add = |r: [f64; 8], b: f64| {
            for j in 0..n {
                let w = weight * r[j];
                if w == 0. {
                    continue;
                }
                for (value, &component) in rows[j][..n].iter_mut().zip(&r) {
                    *value += w * component;
                }
                rows[j][8] += w * b;
            }
        };
        if model == Model::Similarity {
            add([x, -y, 1., 0., 0., 0., 0., 0.], u);
            add([y, x, 0., 1., 0., 0., 0., 0.], v);
        } else {
            add([x, y, 1., 0., 0., 0., -x * u, -y * u], u);
            add([0., 0., 0., x, y, 1., -x * v, -y * v], v);
        }
    }
    let [a, b, c, d, e, f, g, h] = solve(rows, n)?;
    let mut m = if model == Model::Similarity {
        if a * a + b * b < 1e-8 {
            return None;
        }
        [[a, -b, c], [b, a, d], [0., 0., 1.]]
    } else {
        let det = a * (e - f * h) - b * (d - f * g) + c * (d * h - e * g);
        if det.abs() < 1e-8 {
            return None;
        }
        [[a, b, c], [d, e, f], [g, h, 1.]]
    };
    // Undo both normalizations. The denominator at the source centroid
    // remains 1 until the final conventional H[2][2] scaling.
    for row in &mut m {
        row[0] *= src.scale;
        row[1] *= src.scale;
        row[2] -= row[0] * src.x + row[1] * src.y;
    }
    let denominator = m[2];
    for (row, offset) in m.iter_mut().zip([dst.x, dst.y]) {
        for (v, w) in row.iter_mut().zip(denominator) {
            *v = *v / dst.scale + offset * w;
        }
    }
    let [gx, gy, w0] = m[2];
    if model == Model::Planar
        && ids.iter().any(|&i| {
            let [x, y] = pairs[i].0;
            gx * x as f64 + gy * y as f64 + w0 <= 1e-6
        })
    {
        return None;
    }
    if w0.abs() > 1e-10 {
        m = m.map(|row| row.map(|v| v / w0));
    }
    m.iter().flatten().all(|x| x.is_finite()).then_some(m)
}

/// Minimize the sum of squared reprojection errors clipped at the inlier
/// threshold. Early rejection makes bad hypotheses cheap on long tracks.
fn score(
    m: &Matrix,
    pairs: &[Pair],
    limit: f64,
    best: f64,
    ids: &mut Vec<usize>,
) -> Option<(f64, f32)> {
    ids.clear();
    let (mut cost, mut error) = (0., 0.);
    let mut sign = 0.;
    for (i, &(p, [x, y])) in pairs.iter().enumerate() {
        let (d, w) = project(m, p).map_or((f64::INFINITY, 0.), |([u, v], w)| {
            ((u - x as f64).powi(2) + (v - y as f64).powi(2), w)
        });
        if d <= limit {
            // A visible patch cannot span the line at infinity.
            if w * sign < 0. {
                return None;
            }
            sign = w.signum();
            ids.push(i);
            error += d;
        }
        cost += d.min(limit);
        if cost >= best {
            return None;
        }
    }
    (!ids.is_empty()).then(|| (cost, (error / ids.len() as f64).sqrt() as f32))
}

/// Fit a source-to-destination transform. Tolerance and RMS are Euclidean
/// distances in destination pixels. Require at least one match beyond the
/// minimal sample and one third support when redundant matches are available.
pub fn fit(model: Model, pairs: &[Pair], tolerance: f32) -> Option<Fit> {
    let k = match model {
        Model::Similarity => 2,
        Model::Affine => 3,
        Model::Planar => 4,
    };
    let n = pairs.len();
    if n < k
        || !tolerance.is_finite()
        || tolerance <= 0.
        || pairs
            .iter()
            .any(|(a, b)| a.iter().chain(b).any(|x| !x.is_finite()))
    {
        return None;
    }
    let required = if n == k {
        k
    } else {
        (k + 1).max(n.div_ceil(3))
    };
    let mut best = None;
    let mut cost = f64::INFINITY;
    let limit = (tolerance as f64).powi(2);
    let mut ids = Vec::with_capacity(n);
    let mut trials = if n == k { 1 } else { 512 };
    // Fixed local PRNG for identical fits across independent worker threads.
    let mut rng = 0x9e3779b97f4a7c15u64;
    for trial in 0..512 {
        if trial >= trials {
            break;
        }
        let mut sample = [0; 4];
        for i in 0..k {
            loop {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let id = (rng % n as u64) as usize;
                if !sample[..i].contains(&id) {
                    sample[i] = id;
                    break;
                }
            }
        }
        let Some(mut matrix) = estimate(model, pairs, &sample[..k], None) else {
            continue;
        };
        for iteration in 0..4 {
            let Some((loss, rms)) = score(&matrix, pairs, limit, cost, &mut ids) else {
                break;
            };
            if ids.len() < required {
                // A noisy four-corner homography can miss good points far
                // from its sample. Try one local refit of a promising set
                // before discarding it, without relaxing the acceptance gate.
                if iteration == 0
                    && ids.len() > k
                    && ids.len() * 2 >= required
                    && let Some(next) = estimate(model, pairs, &ids, Some(&matrix))
                {
                    matrix = next;
                    continue;
                }
                break;
            }
            cost = loss;
            let fit = best.get_or_insert_with(|| Fit {
                matrix,
                inliers: Vec::with_capacity(n),
                rms,
            });
            fit.matrix = matrix;
            fit.rms = rms;
            std::mem::swap(&mut ids, &mut fit.inliers);
            // 99.9% sampling target, accounting for no replacement within a draw.
            let prob = (0..k)
                .map(|j| (fit.inliers.len() - j) as f64 / (n - j) as f64)
                .product::<f64>();
            let bound = (0.001f64.ln() / (-prob).ln_1p()).ceil() as usize;
            trials = trials.min(bound.max(16));
            if iteration == 3 || (model != Model::Planar && ids == fit.inliers) {
                break;
            }
            let Some(next) = estimate(model, pairs, &fit.inliers, Some(&matrix)) else {
                break;
            };
            matrix = next;
        }
        if best.as_ref().is_some_and(|f| f.inliers.len() == n) {
            break;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    const CASES: [(Model, usize, Matrix); 3] = [
        (
            Model::Similarity,
            2,
            [[0.98, -0.07, 300.], [0.07, 0.98, -140.], [0., 0., 1.]],
        ),
        (
            Model::Affine,
            3,
            [[1.03, -0.07, 30.], [0.02, 0.97, 40.], [0., 0., 1.]],
        ),
        (
            Model::Planar,
            4,
            [
                [1.04, -0.03, 140.],
                [0.02, 1.02, 60.],
                [0.00007, -0.00008, 1.],
            ],
        ),
    ];

    fn close(p: V, q: V, tolerance: f32) {
        assert!(
            (p[0] - q[0]).hypot(p[1] - q[1]) <= tolerance,
            "{p:?} vs {q:?}"
        );
    }

    fn warp(m: Matrix, p: V) -> V {
        let [x, y] = p.map(f64::from);
        let [u, v, w] = m.map(|[a, b, c]| a * x + b * y + c);
        [(u / w) as f32, (v / w) as f32]
    }

    #[test]
    fn exact_minimal_samples() {
        let points = [[210., 380.], [3060., 250.], [940., 1750.], [3780., 2100.]];
        for (model, k, m) in CASES {
            let pairs = points.map(|p| (p, warp(m, p)));
            assert!(fit(model, &pairs[..k - 1], 0.1).is_none());
            let found = fit(model, &pairs[..k], 0.1).unwrap();
            assert_eq!(found.inliers.len(), k);
            assert_eq!(found.matrix[2][2], 1.);
            assert!(found.rms < 0.001);
            for p in [[0., 0.], [2070., 1250.], [3640., 1950.]] {
                close(found.map(p).unwrap(), warp(m, p), 0.001);
            }
        }
    }

    #[test]
    fn repeatable_consensus_in_noisy_4k_patch() {
        for (model, _, m) in CASES {
            let mut good = Vec::new();
            let pairs: Vec<_> = (0..120)
                .map(|i| {
                    let p = [3200. + (i % 12) as f32 * 46., 1820. + (i / 12) as f32 * 32.];
                    let mut q = warp(m, p);
                    if (i * 13) % 5 < 2 {
                        // A second moving plane, not just independent bad pixels.
                        q = [p[0] + 52., p[1] - 14.];
                    } else {
                        q[0] += (i as f32 * 0.7).sin() * 0.12;
                        q[1] += (i as f32 * 1.6).cos() * 0.12;
                        good.push(i);
                    }
                    (p, q)
                })
                .collect();
            let found = fit(model, &pairs, 0.8).unwrap();
            assert_eq!(found.inliers, good);
            assert!((0.08..0.13).contains(&found.rms));
            assert_eq!(found.matrix, fit(model, &pairs, 0.8).unwrap().matrix);
            for p in [[3210., 1820.], [3450., 1940.], [3730., 2130.]] {
                close(found.map(p).unwrap(), warp(m, p), 0.1);
            }
        }
    }

    #[test]
    fn projective_tangent_is_local_derivative() {
        // f(x, y) = (2x, 3y) / (1 + x/128). At (128,64),
        // df/dx = (0.5, -0.375), df/dy = (0, 1.5).
        let m = [[2., 0., 0.], [0., 3., 0.], [1. / 128., 0., 1.]];
        let pairs = [[0., 0.], [128., 0.], [0., 128.], [128., 128.]].map(|p| (p, warp(m, p)));
        let f = fit(Model::Planar, &pairs, 0.01).unwrap();
        close(f.tangent([128., 64.], [16., 4.]).unwrap(), [8., 0.], 0.001);
        assert!(f.map([-128., 64.]).is_none());
        assert!(f.tangent([-128., 64.], [1., 1.]).is_none());
        assert!(f.map([f32::NAN, 1.]).is_none());
        assert!(f.tangent([32., 32.], [f32::INFINITY, 0.]).is_none());
    }

    #[test]
    fn projective_pole_may_lie_outside_but_never_inside_the_patch() {
        let m = [[1., 0., 100.], [0., 1., 8.], [1. / 128., 0., 0.]];
        let pairs = [[128., 0.], [256., 0.], [128., 128.], [256., 128.]].map(|p| (p, warp(m, p)));
        let f = fit(Model::Planar, &pairs, 0.01).unwrap();
        assert!(f.map([0., 0.]).is_none());
        close(f.map([192., 64.]).unwrap(), warp(m, [192., 64.]), 0.001);
        let crossing =
            [[-128., 0.], [256., 0.], [-128., 128.], [256., 128.]].map(|p| (p, warp(m, p)));
        assert!(fit(Model::Planar, &crossing, 0.01).is_none());
    }

    #[test]
    fn singular_and_unsupported_correspondences_fail() {
        let line = [[0., 0.], [1., 2.], [4., 8.], [5., 10.]].map(|p| (p, p));
        let triangle = [[0., 0.], [1., 2.], [4., 8.], [0., 10.]].map(|p| (p, p));
        let collapsed = triangle.map(|(p, _)| (p, [p[0], 0.]));
        assert!(fit(Model::Planar, &triangle, 1.).is_none());
        for model in [Model::Affine, Model::Planar] {
            assert!(fit(model, &line, 1.).is_none());
            assert!(fit(model, &collapsed, 1.).is_none());
        }
        let incoherent: Vec<_> = (0..60)
            .map(|i| {
                let x = i as f32;
                (
                    [x % 10., (x / 10.).floor()],
                    [100. * x.sin(), 150. * (x * 0.7).cos()],
                )
            })
            .collect();
        for (model, _, _) in CASES {
            assert!(fit(model, &[([1., 1.], [2., 2.]); 6], 1.).is_none());
            assert!(fit(model, &incoherent, 0.001).is_none());
        }
        for t in [0., -1., f32::NAN, f32::INFINITY] {
            assert!(fit(Model::Similarity, &line, t).is_none());
        }
        let mut bad = line;
        bad[1].1[1] = f32::NAN;
        assert!(fit(Model::Similarity, &bad, 0.5).is_none());
    }
}
