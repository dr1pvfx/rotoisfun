//! Motion estimation is independent of the destination splines. Sample one
//! plane, reject occluders, then carry any number of attached shapes in one pass.
use super::{
    Frames, Method, Track,
    fit::{self, Fit, Model},
    validate,
};
use crate::{
    model::{Key, Project, Shape, V, minus, mix, plus},
    render,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

type Keys = BTreeMap<i32, Key>;
type Pair = (V, V);

struct Selection<'a> {
    targets: Vec<&'a Shape>,
    region: Option<&'a Shape>,
    exclude: Vec<&'a Shape>,
}

impl<'a> Selection<'a> {
    fn new(p: &'a Project, q: &Track) -> Result<Self> {
        let find = |id: &String| {
            p.shapes
                .iter()
                .find(|s| &s.id == id)
                .with_context(|| format!("unknown spline {id:?}"))
        };
        let targets = std::iter::once(&q.id)
            .chain(&q.also)
            .map(find)
            .collect::<Result<Vec<_>>>()?;
        let region = q.region.as_ref().map(find).transpose()?;
        let exclude = q.exclude.iter().map(find).collect::<Result<Vec<_>>>()?;
        let mut used = BTreeSet::new();
        for s in targets.iter().chain(&region).chain(&exclude) {
            ensure!(
                used.insert(&s.id),
                "duplicate tracking or mask id {:?}",
                s.id
            );
        }
        let mut count = 0;
        for s in &targets {
            for f in [q.from, q.to] {
                ensure!(s.at(f.into()).is_some(), "shape {} inactive at {f}", s.id);
                ensure!(
                    !q.bidirectional || s.keys.contains_key(&f),
                    "bidirectional needs explicit keys on {} at both endpoints",
                    s.id
                );
            }
            count += s.keys.first_key_value().unwrap().1.points.len();
        }
        if let Some(s) = region {
            ensure!(
                [q.from, q.to].iter().all(|&f| mask_at(s, f).is_some()),
                "region must span the track"
            );
        }
        ensure!(
            count <= 8192 && count * (q.from.abs_diff(q.to) as usize + 1) <= 2_000_000,
            "split large tracks into shorter ranges or smaller groups"
        );
        Ok(Self {
            targets,
            region,
            exclude,
        })
    }
    fn holdouts(&self, f: i32) -> Vec<Mask> {
        self.exclude
            .iter()
            .filter_map(|s| mask_at(s, f))
            .map(|k| Mask::new(&k))
            .collect()
    }
}

// Disabled layers are useful as measurement masks without adding alpha.
fn mask_at(s: &Shape, f: i32) -> Option<Key> {
    if s.start.is_some_and(|start| start > f) || s.end.is_some_and(|end| end < f) {
        return None;
    }
    s.interpolate(f.into())
}

struct Mask {
    bounds: [f32; 4],
    edges: Vec<[V; 2]>,
}
impl Mask {
    fn new(key: &Key) -> Self {
        let edges = render::outline(key);
        let mut bounds = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        for &[[x, y], _] in &edges {
            bounds[0] = bounds[0].min(x);
            bounds[1] = bounds[1].min(y);
            bounds[2] = bounds[2].max(x);
            bounds[3] = bounds[3].max(y);
        }
        Self { bounds, edges }
    }
    fn contains(&self, [x, y]: V) -> bool {
        let [l, t, r, b] = self.bounds;
        if x < l || x > r || y < t || y > b {
            return false;
        }
        let mut inside = false;
        for &[[a, b], [c, d]] in &self.edges {
            if (b > y) != (d > y) && x < (c - a) * (y - b) / (d - b) + a {
                inside = !inside;
            }
        }
        inside
    }
}
fn blocked(masks: &[Mask], p: V) -> bool {
    masks.iter().any(|m| m.contains(p))
}

fn seeds(frames: &mut Frames<'_>, region: &Key, exclude: &[Mask], budget: usize) -> Vec<V> {
    let mask = Mask::new(region);
    let [l, t, r, b] = mask.bounds;
    let (l, t, r, b) = (
        l.max(0.),
        t.max(0.),
        r.min(frames.project.width as f32),
        b.min(frames.project.height as f32),
    );
    if r <= l || b <= t {
        return vec![];
    }
    let mut candidates = Vec::new();
    if let Some(flow) = &mut frames.flow {
        candidates = flow.corners([l, t, r, b], budget * 2);
        candidates.retain(|&p| mask.contains(p) && !blocked(exclude, p));
    }
    if candidates.len() > budget {
        // Decimate across the whole sorted cloud, avoiding a crop to one side.
        return (0..budget)
            .map(|i| candidates[i * candidates.len() / budget])
            .collect();
    }
    // A regular grid helps smooth surfaces where the strongest features are
    // all in one corner. Include contour knots when corners alone are scarce.
    let wanted = if frames.flow.is_none() {
        budget
    } else {
        budget.min(36)
    };
    if candidates.len() < wanted {
        for v in &region.points {
            if candidates.len() >= wanted {
                break;
            }
            let [x, y] = v.p;
            if x >= l
                && x <= r
                && y >= t
                && y <= b
                && !blocked(exclude, v.p)
                && separated(&candidates, v.p)
            {
                candidates.push(v.p);
            }
        }
        let n = wanted.saturating_sub(candidates.len());
        let cols = ((n as f32 * (r - l) / (b - t)).sqrt().round() as usize).clamp(1, n.max(1));
        let rows = n.div_ceil(cols);
        for j in 0..rows {
            for i in 0..cols {
                let p = [
                    l + (i as f32 + 0.5) * (r - l) / cols as f32,
                    t + (j as f32 + 0.5) * (b - t) / rows as f32,
                ];
                if mask.contains(p) && !blocked(exclude, p) && separated(&candidates, p) {
                    candidates.push(p);
                    if candidates.len() >= wanted {
                        return candidates;
                    }
                }
            }
        }
    }
    candidates
}
fn separated(points: &[V], p: V) -> bool {
    points.iter().all(|&a| distance(a, p) >= 2.)
}
pub(super) fn distance(a: V, b: V) -> f32 {
    let [x, y] = minus(a, b);
    (x * x + y * y).sqrt()
}
pub(super) fn within(a: V, b: V, search: u32) -> bool {
    minus(a, b).iter().all(|d| d.abs() <= search as f32 + 1e-3)
}

// Test the local map over the entire control hull, including extrapolated
// followers. A small residual on the reference alone cannot rule out a pole,
// a fold, or extreme magnification on the opposite side of the silhouette.
fn safe(fit: &Fit, key: &Key, search: u32) -> bool {
    key.points.iter().all(|v| {
        if !fit.map(v.p).is_some_and(|q| within(q, v.p, search)) {
            return false;
        }
        [v.p, plus(v.p, v.i), plus(v.p, v.o)].into_iter().all(|p| {
            let (Some([a, c]), Some([b, d])) = (fit.tangent(p, [1., 0.]), fit.tangent(p, [0., 1.]))
            else {
                return false;
            };
            let det = a * d - b * c;
            (0.25..=4.).contains(&det) && a * a + b * b + c * c + d * d <= det * 4.
        })
    })
}
struct Solve {
    model: &'static str,
    fit: Fit,
}
fn solve(q: &Track, pairs: &[Pair], keys: &[Key], region: &Key) -> Option<Solve> {
    let mut best = None;
    let mut cost = f32::INFINITY;
    for (model, method, label, minimum, penalty) in [
        (Model::Similarity, Method::Similarity, "similarity", 3, 0.),
        (Model::Affine, Method::Affine, "affine", 5, 0.55),
        (Model::Planar, Method::Planar, "planar", 7, 1.1),
    ] {
        if !matches!(q.method, Method::Auto | Method::Flow) && q.method != method {
            continue;
        }
        if pairs.len() < minimum {
            continue;
        }
        let Some(fit) = fit::fit(model, pairs, q.tolerance) else {
            continue;
        };
        let n = fit.inliers.len();
        if n < minimum
            || !safe(&fit, region, q.search)
            || !keys.iter().all(|k| safe(&fit, k, q.search))
        {
            continue;
        }
        // A more flexible transform must earn its extra parameters. Penalize
        // unsupported points as a full tolerance of reprojection error.
        let score = (pairs.len() - n) as f32 + n as f32 * (fit.rms / q.tolerance).powi(2) + penalty;
        if score < cost {
            best = Some(Solve { model: label, fit });
            cost = score;
        }
        if cost < 0.55 {
            break;
        }
    }
    best
}
fn warp(key: &Key, fit: &Fit) -> Result<Key> {
    let mut k = key.clone();
    k.hold = false;
    for v in &mut k.points {
        v.i = fit.tangent(v.p, v.i).context("invalid in tangent")?;
        v.o = fit.tangent(v.p, v.o).context("invalid out tangent")?;
        v.p = fit.map(v.p).context("invalid projection")?;
    }
    Ok(k)
}

// Fit the dominant plane first. A local flow sample contributes only the
// difference from that plane. Smooth the residual along each closed contour,
// never smoothing across unrelated shapes or across time in screen space.
fn deform(old: &Key, new: &mut Key, hits: &[Option<V>], search: u32) -> usize {
    let n = hits.len();
    let mut used = 0;
    let residual: Vec<_> = hits
        .iter()
        .zip(&new.points)
        .map(|(h, v)| {
            h.filter(|&p| distance(p, v.p) <= (search as f32 * 0.4).clamp(3., 24.))
                .map(|p| {
                    used += 1;
                    minus(p, v.p)
                })
        })
        .collect();
    for (i, v) in new.points.iter_mut().enumerate() {
        let a = residual[(i + n - 1) % n];
        let b = residual[(i + 1) % n];
        let near = match (a, b) {
            (Some(a), Some(b)) => mix(a, b, 0.5),
            _ => a.or(b).unwrap_or_default(),
        };
        let delta = match residual[i] {
            Some(d) => mix(d, near, 0.18),
            None => mix(
                [0., 0.],
                near,
                if a.is_some() && b.is_some() {
                    0.7
                } else {
                    0.25
                },
            ),
        };
        let updated = plus(v.p, delta);
        if within(updated, old.points[i].p, search) {
            v.p = updated;
        }
    }
    used
}

// Estimate the derivative of the residual warp along the local chord.
// Apply the same linear map to both handles, preserving a smooth join.
// Skip degenerate chords and large discontinuities near occlusions.
fn adjust_tangents(baseline: &[V], key: &mut Key) {
    let n = baseline.len();
    for i in 0..n {
        let (a, b) = ((i + n - 1) % n, (i + 1) % n);
        let chord = minus(baseline[b], baseline[a]);
        let len2 = chord[0] * chord[0] + chord[1] * chord[1];
        if len2 < 16. {
            continue;
        }
        let delta = minus(minus(key.points[b].p, key.points[a].p), chord);
        if delta[0] * delta[0] + delta[1] * delta[1] > 0.0625 * len2 {
            continue;
        }
        let v = &mut key.points[i];
        for handle in [&mut v.i, &mut v.o] {
            let weight = (handle[0] * chord[0] + handle[1] * chord[1]) / len2;
            *handle = plus(*handle, delta.map(|x| x * weight));
        }
    }
}

struct Pass {
    keys: Vec<Keys>,
    reached: i32,
    stopped: Value,
    anchors: Vec<i32>,
    scores: Vec<Value>,
    steps: usize,
    review: BTreeSet<i32>,
}
impl Pass {
    fn stop(&mut self, f: i32, reason: &str, samples: usize, matches: usize) {
        self.stopped = json!({"frame":f,"reason":reason,"samples":samples,"matches":matches});
        self.review.insert(f);
    }
    fn count(&self) -> usize {
        self.keys.iter().map(Keys::len).sum()
    }
}
fn pass(p: &Project, q: &Track, sel: &Selection<'_>, from: i32, to: i32) -> Result<Pass> {
    let mut frames = Frames::new(p, from, to, q.search, q.backend)?;
    let mut keys: Vec<_> = sel
        .targets
        .iter()
        .map(|s| s.at(from.into()).unwrap())
        .collect();
    let mut reference = sel.region.and_then(|s| mask_at(s, from));
    let mut out = Pass {
        keys: vec![Keys::new(); keys.len()],
        reached: from,
        stopped: Value::Null,
        anchors: vec![],
        scores: vec![],
        steps: 0,
        review: BTreeSet::new(),
    };
    let mut exclude = sel.holdouts(from);
    let mut variance = 0.;
    let mut unanchored = 0;
    while out.reached != to {
        let f = out.reached + frames.step;
        frames.advance(f)?;
        let dest_exclude = sel.holdouts(f);
        let pinned: Vec<_> = sel.targets.iter().map(|s| s.keys.get(&f)).collect();
        let region_pin = sel.region.and_then(|s| s.keys.get(&f));
        if pinned[0].is_some() {
            out.anchors.push(f);
        }
        if pinned.iter().all(|k| k.is_some())
            && (f == to || reference.is_none() || region_pin.is_some())
        {
            keys = pinned.iter().map(|k| k.unwrap().clone()).collect();
            reference = region_pin.cloned();
            out.reached = f;
            exclude = dest_exclude;
            variance = 0.;
            unanchored = 0;
            continue;
        }
        let region = reference.as_ref().unwrap_or(&keys[0]);
        let mut src = seeds(&mut frames, region, &exclude, q.features);
        let n = src.len();
        if n < 3 {
            out.stop(f, "insufficient visible feature region", n, 0);
            break;
        }
        let vertices: Vec<_> = if q.method == Method::Flow {
            keys.iter()
                .flat_map(|k| k.points.iter().map(|v| v.p))
                .collect()
        } else {
            vec![]
        };
        if frames.flow.is_none() {
            src.extend(&vertices);
        }
        let dst = frames.follow(&src)?;
        let pairs: Vec<_> = src
            .iter()
            .take(n)
            .zip(&dst)
            .filter_map(|(&a, &b)| b.filter(|&x| !blocked(&dest_exclude, x)).map(|x| (a, x)))
            .collect();
        let Some(Solve { model, fit }) = solve(q, &pairs, &keys, region) else {
            out.stop(
                f,
                "insufficient consistent motion or unsafe transform",
                n,
                pairs.len(),
            );
            break;
        };
        let mut predicted = if q.bidirectional && q.method == Method::Flow {
            super::prior::predict(
                &sel.targets,
                &keys,
                out.reached,
                f,
                [from.min(to), from.max(to)],
            )
        } else {
            Vec::new()
        };
        let mut local = vec![];
        let mut luma = None;
        if !vertices.is_empty() {
            if let Some(flow) = &mut frames.flow {
                let guess = if predicted.is_empty() {
                    vertices
                        .iter()
                        .map(|&v| fit.map(v).context("invalid flow prediction"))
                        .collect::<Result<Vec<_>>>()?
                } else {
                    predicted.clone()
                };
                let hits = flow.track(&vertices, Some(&guess), q.search);
                let mut count = 0;
                let mut total = 0.;
                for hit in hits {
                    local.push(hit.map(|h| {
                        count += 1;
                        total += h.error;
                        h.pos
                    }));
                }
                if count > 0 {
                    luma = Some(total / count as f32);
                }
            } else {
                local.extend_from_slice(&dst[n..]);
            }
            for (hit, &v) in local.iter_mut().zip(&vertices) {
                if blocked(&exclude, v) || hit.is_some_and(|x| blocked(&dest_exclude, x)) {
                    *hit = None;
                }
            }
        }
        let common = if predicted.is_empty() || pinned[0].is_some() {
            None
        } else {
            let n = keys[0].points.len();
            super::prior::shift(&predicted[..n], &local[..n])
        };
        let mut offset = 0;
        let mut direct = 0;
        let mut attempted = 0;
        for (i, key) in keys.iter_mut().enumerate() {
            let count = key.points.len();
            if let Some(anchor) = pinned[i] {
                *key = anchor.clone();
            } else {
                let mut next = warp(key, &fit)?;
                if !local.is_empty() {
                    let range = offset..offset + count;
                    let hits = &mut local[range.clone()];
                    let baseline: Vec<_> = next.points.iter().map(|v| v.p).collect();
                    // Only the leader supplies shared motion. When it lacks
                    // evidence, each follower must support its own prior.
                    if !predicted.is_empty()
                        && super::prior::guide(
                            common,
                            &vertices[range.clone()],
                            &mut predicted[range.clone()],
                            hits,
                            q.tolerance * 0.7,
                            q.search,
                        )
                    {
                        for ((v, src), &dst) in next
                            .points
                            .iter_mut()
                            .zip(&key.points)
                            .zip(&predicted[range])
                        {
                            if within(src.p, dst, q.search) {
                                v.p = dst;
                            }
                        }
                    }
                    direct += deform(key, &mut next, hits, q.search);
                    adjust_tangents(&baseline, &mut next);
                    attempted += count;
                }
                if out.reached == from && !sel.targets[i].keys.contains_key(&from) {
                    out.keys[i].insert(from, key.clone());
                }
                out.keys[i].insert(f, next.clone());
                *key = next;
            }
            offset += count;
        }
        if let Some(r) = &mut reference {
            *r = if let Some(anchor) = region_pin {
                anchor.clone()
            } else {
                warp(r, &fit)?
            };
        }
        let inliers = fit.inliers.len();
        // This is a review heuristic, not a confidence interval. Short-step
        // fits alone can look excellent while a long unanchored track drifts.
        unanchored += 1;
        variance += fit.rms.powi(2);
        let drift_risk = !q.bidirectional && unanchored >= 8 && variance > q.tolerance.powi(2);
        if drift_risk
            || inliers < 6
            || inliers * 2 < pairs.len()
            || pairs.len() * 4 < n
            || fit.rms > 0.65 * q.tolerance
            || direct * 2 < attempted
        {
            out.review.insert(f);
        }
        out.steps += 1;
        if q.detail || out.scores.len() < 64 {
            let mut score = json!({"frame":f,"model":model,"samples":n,"matches":pairs.len(),"inliers":inliers,
                "rms":(fit.rms*1000.).round()/1000.});
            if drift_risk {
                score["drift_risk"] = json!(true);
            }
            if q.detail {
                score["matrix"] = json!(fit.matrix);
            }
            if attempted > 0 {
                score["local"] = json!({"direct":direct,"total":attempted,"mean_luma_error":luma});
            }
            out.scores.push(score);
        }
        exclude = dest_exclude;
        out.reached = f;
    }
    Ok(out)
}

// Blend independently solved curves between each pair of artist keys, using
// time within that specific interval. Compare *before* blending to expose
// drift even if the blend itself looks smooth.
fn blend(q: &Track, sel: &Selection<'_>, forward: &mut Pass, reverse: &Pass) -> Result<Vec<Value>> {
    let mut worst = vec![];
    forward.review.extend(&reverse.review);
    for (i, s) in sel.targets.iter().enumerate() {
        let mut peak = 0f32;
        let mut at = None;
        for (&f, key) in &mut forward.keys[i] {
            let other = reverse.keys[i]
                .get(&f)
                .context("incomplete reverse track")?;
            let (&lo, _) = s
                .keys
                .range(..f)
                .next_back()
                .context("missing lower anchor")?;
            let (&hi, _) = s.keys.range(f..).next().context("missing upper anchor")?;
            let t = (f - lo) as f32 / (hi - lo) as f32;
            let t = if q.from < q.to { t } else { 1. - t };
            for (point, (a, b)) in key.points.iter_mut().zip(&other.points).enumerate() {
                let d = distance(a.p, b.p);
                if d > peak || at.is_none() {
                    peak = d;
                    at = Some((f, point));
                }
                if d > 2. * q.tolerance {
                    forward.review.insert(f);
                }
                a.p = mix(a.p, b.p, t);
                a.i = mix(a.i, b.i, t);
                a.o = mix(a.o, b.o, t);
            }
            key.opacity += (other.opacity - key.opacity) * t;
            key.feather += (other.feather - key.feather) * t;
        }
        // Blending can introduce an extra displacement if the two pinned
        // poses are incompatible. Enforce the travel limit on the actual
        // saved curves, including the join to each manual key.
        let generated = &forward.keys[i];
        for (&f, key) in generated {
            for other in [f - 1, f + 1] {
                let adjacent = generated
                    .get(&other)
                    .or_else(|| s.keys.get(&other))
                    .context("missing adjacent blended key")?;
                if let Some(point) = key
                    .points
                    .iter()
                    .zip(&adjacent.points)
                    .position(|(a, b)| !within(a.p, b.p, q.search))
                {
                    forward.stopped = json!({"frame":f,"id":s.id,"point":point,"reason":"blended motion exceeds search"});
                    forward.review.insert(f);
                    break;
                }
            }
            if !forward.stopped.is_null() {
                break;
            }
        }
        if let Some((frame, point)) = at {
            worst.push((
                peak,
                json!({"id":s.id,"frame":frame,"point":point,"px":peak}),
            ));
        }
    }
    worst.sort_by(|a, b| b.0.total_cmp(&a.0));
    Ok(worst.into_iter().take(8).map(|(_, x)| x).collect())
}

pub(super) fn run(p: &mut Project, q: &Track) -> Result<Value> {
    validate(p, q.from, q.to, q.search)?;
    ensure!(
        (12..=1024).contains(&q.features),
        "features must be 12..1024"
    );
    ensure!(
        (0.1..=16.).contains(&q.tolerance),
        "tolerance must be 0.1..16 pixels"
    );
    let span = q.from.abs_diff(q.to);
    ensure!(
        span <= 10000 && (!q.detail || span <= 512),
        "split tracks into at most 10000 intervals, 512 for detail"
    );
    let sel = Selection::new(p, q)?;
    let mut out = pass(p, q, &sel, q.from, q.to)?;
    let mut back = Value::Null;
    if q.bidirectional && out.stopped.is_null() {
        let reverse = pass(p, q, &sel, q.to, q.from)?;
        if reverse.stopped.is_null() {
            let worst = blend(q, &sel, &mut out, &reverse)?;
            let peak = worst.first().and_then(|a| a["px"].as_f64()).unwrap_or(0.);
            if q.max_disagreement.is_some_and(|limit| peak > limit as f64) {
                out.stopped = json!({"frame":worst[0]["frame"],"reason":"bidirectional disagreement exceeds limit","limit":q.max_disagreement,"worst":worst[0]});
                out.review
                    .insert(worst[0]["frame"].as_i64().unwrap() as i32);
            }
            back = json!({"reached":reverse.reached,"max_disagreement_px":peak,"worst":worst,"scores":reverse.scores});
        } else {
            out.review.extend(&reverse.review);
            out.stopped = reverse.stopped;
            out.stopped["direction"] = json!("reverse");
            back = json!({"reached":reverse.reached,"scores":reverse.scores});
        }
    }
    let count = out.count();
    let result = json!({"id":q.id,"also":q.also,"from":q.from,"to":q.to,"backend":q.backend,
        "reached":out.reached,"written":count,"anchors":out.anchors,
        "low_confidence":out.review,"stopped":out.stopped,"scores":out.scores,
        "steps":out.steps,"scores_truncated":out.scores.len()<out.steps,"reverse":back});
    if out.stopped.is_null() || !(q.strict || q.bidirectional) {
        for (id, keys) in std::iter::once(&q.id).chain(&q.also).zip(out.keys) {
            let s = p
                .shapes
                .iter_mut()
                .find(|s| &s.id == id)
                .context("missing target")?;
            s.keys.extend(keys);
        }
        p.validate()?;
    }
    Ok(result)
}
