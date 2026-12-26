//! Motion priors for flow between known poses. Evaluate the displacement of
//! the authored path, not its absolute position, so measured detail survives.
use super::spline::{distance, within};
use crate::model::{Key, Shape, V, minus, plus};

fn mul(p: V, k: f32) -> V {
    [p[0] * k, p[1] * k]
}

/// Cubic Hermite with centered velocities on non-uniformly spaced keys.
/// Endpoint velocities use a one-sided quadratic when available. No samples across the
/// requested interval boundaries influence this track.
fn curve(s: &Shape, f: i32, bounds: [i32; 2]) -> Vec<V> {
    if let Some(key) = s.keys.get(&f) {
        return key.points.iter().map(|v| v.p).collect();
    }
    // Both endpoints are mandatory keys in a two-way solve.
    let (&a, first) = s.keys.range(..f).next_back().unwrap();
    let (&b, last) = s.keys.range(f..).next().unwrap();
    let prev = s.keys.range(bounds[0]..a).next_back();
    let next = s
        .keys
        .range((b + 1)..)
        .next()
        .filter(|&(&n, _)| n <= bounds[1]);
    let length = (b - a) as f32;
    let t = (f - a) as f32 / length;
    let u = 1. - t;
    first
        .points
        .iter()
        .zip(&last.points)
        .enumerate()
        .map(|(i, (l, r))| {
            let delta = minus(r.p, l.p);
            let mut left = prev.map_or(delta, |(&k, p)| {
                mul(minus(r.p, p.points[i].p), length / (b - k) as f32)
            });
            let mut right = next.map_or(delta, |(&k, p)| {
                mul(minus(p.points[i].p, l.p), length / (k - a) as f32)
            });
            // Match the interior slope of the adjacent quadratic. With
            // just two keys this reduces to the straight secant.
            if prev.is_none() {
                left = minus(mul(delta, 2.), right);
            }
            if next.is_none() {
                right = minus(mul(delta, 2.), left);
            }
            plus(
                plus(l.p, mul(delta, t * t * (1. + 2. * u))),
                mul(minus(mul(left, u), mul(right, t)), u * t),
            )
        })
        .collect()
}

pub(super) fn predict(
    shapes: &[&Shape],
    keys: &[Key],
    from: i32,
    to: i32,
    bounds: [i32; 2],
) -> Vec<V> {
    let mut result = Vec::new();
    for (s, key) in shapes.iter().zip(keys) {
        let start = curve(s, from, bounds);
        let end = curve(s, to, bounds);
        result.extend(
            key.points
                .iter()
                .zip(start)
                .zip(end)
                .map(|((v, a), b)| plus(v.p, minus(b, a))),
        );
    }
    result
}

/// Estimate unmodelled motion (e.g. a handheld camera bump) robustly across
/// the primary spline. A linked follower never votes on its parent's path.
pub(super) fn shift(prediction: &[V], hits: &[Option<V>]) -> Option<V> {
    let residual: Vec<_> = hits
        .iter()
        .zip(prediction)
        .filter_map(|(&h, &q)| Some(minus(h?, q)))
        .collect();
    if residual.len() < 3 {
        return None;
    }
    Some(std::array::from_fn(|d| {
        let mut offsets: Vec<_> = residual.iter().map(|v| v[d]).collect();
        let mid = offsets.len() / 2;
        *offsets.select_nth_unstable_by(mid, f32::total_cmp).1
    }))
}

/// Limit individual corrections around the measured shared offset.
pub(super) fn guide(
    common: Option<V>,
    points: &[V],
    prediction: &mut [V],
    hits: &mut [Option<V>],
    limit: f32,
    search: u32,
) -> bool {
    let Some(shift) = common.or_else(|| shift(prediction, hits)) else {
        return false;
    };
    for ((guess, hit), &p) in prediction.iter_mut().zip(hits).zip(points) {
        *guess = plus(*guess, shift);
        if !within(*guess, p, search) {
            continue;
        }
        if let Some(actual) = hit {
            let error = distance(*actual, *guess);
            if error > limit {
                *actual = plus(*guess, mul(minus(*actual, *guess), limit / error));
            }
        }
    }
    true
}
