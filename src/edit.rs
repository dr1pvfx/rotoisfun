use crate::{media, model::*, store};
use anyhow::{Context, Result, ensure};
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::BTreeSet;

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Edit {
    /// Replace the source plate, keeping geometry, timing and canvas fixed.
    Relink {
        source: String,
    },
    /// Insert or replace a vector shape, preserving existing stack order.
    Put {
        shape: Shape,
    },
    /// Add a straight-sided polygon key. Supply channel for a new shape.
    Polygon {
        id: String,
        frame: i32,
        points: Vec<V>,
        channel: Option<String>,
        feather: Option<f32>,
    },
    /// Attach local soft coverage or a mask sequence before vector operations.
    Raster {
        raster: Raster,
    },
    /// Replace a shape's complete key.
    Key {
        id: String,
        frame: i32,
        key: Key,
    },
    /// Edit a single anchor on an existing or interpolated key.
    Point {
        id: String,
        frame: i32,
        index: usize,
        point: Point,
    },
    /// Transform a sampled key or all keys if frame omitted. Rotation is clockwise degrees around pivot (default centroid).
    Transform {
        id: String,
        frame: Option<i32>,
        translate: Option<V>,
        scale: Option<V>,
        degrees: Option<f32>,
        pivot: Option<V>,
    },
    /// Split the segment after index on every key without changing the curve.
    Split {
        id: String,
        index: usize,
        t: Option<f32>,
    },
    /// Delete a point on every key.
    RemovePoint {
        id: String,
        index: usize,
    },
    /// Recalculate smooth Catmull-Rom tangents at all points of a key.
    Smooth {
        id: String,
        frame: i32,
    },
    /// Reduce anchor jitter on consecutive keys. Preserve endpoints, holds,
    /// pinned keys and large motion. max_shift is the full-strength correction
    /// limit in pixels (0,4096]. strength in [0,1] scales accepted corrections.
    Stabilize {
        id: String,
        first: i32,
        last: i32,
        max_shift: f32,
        strength: f32,
        #[serde(default)]
        pinned: BTreeSet<i32>,
    },
    /// Animate opacity/feather or hold outgoing interpolation.
    Style {
        id: String,
        frame: i32,
        opacity: Option<f32>,
        feather: Option<f32>,
        hold: Option<bool>,
    },
    /// Update channel, visibility and compositing mode.
    Layer {
        id: String,
        channel: Option<String>,
        enabled: Option<bool>,
        mode: Option<Mode>,
    },
    /// Set inclusive visibility range. Omitted endpoints extend to shot boundary.
    Lifetime {
        id: String,
        start: Option<i32>,
        end: Option<i32>,
    },
    /// Move a shape within the vector stack (zero is back).
    Order {
        id: String,
        index: usize,
    },
    DeleteKey {
        id: String,
        frame: i32,
    },
    Delete {
        id: String,
    },
    Brief {
        text: String,
    },
}
fn shape<'a>(p: &'a mut Project, id: &str) -> Result<&'a mut Shape> {
    p.shapes
        .iter_mut()
        .find(|s| s.id == id)
        .with_context(|| format!("unknown shape {id}"))
}
fn sample<'a>(p: &'a mut Project, id: &str, f: i32) -> Result<&'a mut Key> {
    let s = shape(p, id)?;
    let k = s.interpolate(f as f64).context("shape needs a key")?;
    Ok(s.keys.entry(f).or_insert(k))
}
pub fn transform(k: &mut Key, d: V, scale: V, degrees: f32, pivot: Option<V>) {
    let pivot = pivot.unwrap_or_else(|| {
        let sum = k.points.iter().fold([0.; 2], |a, b| plus(a, b.p));
        sum.map(|v| v / k.points.len() as f32)
    });
    let (sin, cos) = degrees.to_radians().sin_cos();
    let xform = |[x, y]: V| {
        [
            x * scale[0] * cos - y * scale[1] * sin,
            x * scale[0] * sin + y * scale[1] * cos,
        ]
    };
    for pt in &mut k.points {
        pt.p = plus(plus(pivot, d), xform(minus(pt.p, pivot)));
        pt.o = xform(pt.o);
        pt.i = xform(pt.i);
    }
}
fn split(k: &mut Key, j: usize, t: f32) -> Result<()> {
    let a = *k.points.get(j).context("invalid segment index")?;
    let next = (j + 1) % k.points.len();
    let b = k.points[next];
    let (u, v) = (plus(a.p, a.o), plus(b.p, b.i));
    let (c, d, e) = (mix(a.p, u, t), mix(u, v, t), mix(v, b.p, t));
    let (i, o) = (mix(c, d, t), mix(d, e, t));
    let p = mix(i, o, t);
    k.points[j].o = minus(c, a.p);
    k.points[next].i = minus(e, b.p);
    k.points.insert(
        j + 1,
        Point {
            p,
            i: minus(i, p),
            o: minus(o, p),
        },
    );
    Ok(())
}
fn stabilize(
    s: &mut Shape,
    first: i32,
    last: i32,
    max_shift: f32,
    strength: f32,
    pinned: &BTreeSet<i32>,
) -> Result<()> {
    ensure!(
        max_shift > 0. && max_shift <= 4096. && (0.0..=1.).contains(&strength),
        "stabilize requires max_shift in (0,4096] pixels and strength in [0,1]"
    );
    let first = first.max(s.start.unwrap_or(first));
    let last = last.min(s.end.unwrap_or(last));
    ensure!(first <= last, "shape inactive over stabilization range");
    for frame in pinned {
        ensure!(
            (first..=last).contains(frame) && s.keys.contains_key(frame),
            "pin {frame} must be an existing active key in the selected range"
        );
    }

    // Defer each edit one frame. This keeps both neighbours unfiltered and
    // lets an abrupt change veto corrections on either side of the event.
    let mut keys = s.keys.range_mut(first..=last).peekable();
    let mut prev = keys.next().context("no keys in stabilization range")?;
    let mut pending = Vec::<V>::new();
    let mut shifts = Vec::new();
    let mut skip_next = false;
    let mut eligible = false;
    while let Some((frame, key)) = keys.next() {
        shifts.clear();
        let mut abrupt = false;
        if let Some((next_frame, next)) = keys.peek()
            && *prev.0 == *frame - 1
            && **next_frame == *frame + 1
            && !prev.1.hold
            && !key.hold
        {
            eligible |= !pinned.contains(frame);
            for ((a, b), c) in prev.1.points.iter().zip(&key.points).zip(&next.points) {
                // Centred [1,2,1]/4, expressed as a correction to preserve
                // constant velocity and the offsets of both Bézier handles.
                let [x, y] = plus(minus(a.p, b.p), minus(c.p, b.p)).map(|v| v * 0.25);
                if x * x + y * y > max_shift * max_shift {
                    abrupt = true;
                    break;
                }
                shifts.push([x * strength, y * strength]);
            }
        }
        if !abrupt {
            for (point, &shift) in prev.1.points.iter_mut().zip(&pending) {
                point.p = plus(point.p, shift);
            }
        }
        if abrupt || skip_next || pinned.contains(frame) {
            shifts.clear();
        }
        skip_next = abrupt;
        std::mem::swap(&mut pending, &mut shifts);
        prev = (frame, key);
    }
    ensure!(
        eligible,
        "stabilize needs three consecutive keys with an unpinned center and no held transition"
    );
    Ok(())
}

pub fn apply(p: &mut Project, edits: Vec<Edit>) -> Result<()> {
    ensure!(!edits.is_empty(), "empty edit batch");
    for edit in edits {
        use Edit::*;
        match edit {
            Relink { source } => {
                let changed = media::create(
                    Some(source),
                    (Some(p.width), Some(p.height)),
                    p.first,
                    Some(p.last),
                    Some(p.fps),
                    String::new(),
                )?;
                p.source = changed.source;
                media::plate(p, p.last)?;
            }
            Put { shape: s } => {
                if let Some(old) = p.shapes.iter_mut().find(|old| old.id == s.id) {
                    *old = s
                } else {
                    p.shapes.push(s)
                }
            }
            Polygon {
                id,
                frame,
                points,
                channel,
                feather,
            } => {
                let k = crate::model::Key {
                    points: points
                        .into_iter()
                        .map(|p| crate::model::Point {
                            p,
                            ..Default::default()
                        })
                        .collect(),
                    opacity: 1.,
                    hold: false,
                    feather: feather.unwrap_or(0.),
                };
                if let Ok(s) = shape(p, &id) {
                    s.keys.insert(frame, k);
                    if let Some(c) = channel {
                        s.channel = c
                    }
                } else {
                    p.shapes.push(Shape {
                        id,
                        channel: channel.unwrap_or("main".into()),
                        enabled: true,
                        mode: Mode::Add,
                        start: None,
                        end: None,
                        keys: [(frame, k)].into(),
                    })
                }
            }
            Raster { raster: mut r } => {
                r.source = store::resolve(r.source.as_ref())?
                    .to_str()
                    .context("invalid source")?
                    .into();
                p.range(r.first, r.last)?;
                media::mask(p, &r, r.first)?;
                if let Some(old) = p.rasters.iter_mut().find(|old| old.id == r.id) {
                    *old = r
                } else {
                    p.rasters.push(r)
                }
            }
            Key { id, frame, key } => {
                shape(p, &id)?.keys.insert(frame, key);
            }
            Point {
                id,
                frame,
                index,
                point,
            } => {
                *sample(p, &id, frame)?
                    .points
                    .get_mut(index)
                    .context("invalid point index")? = point
            }
            Transform {
                id,
                frame,
                translate,
                scale,
                degrees,
                pivot,
            } => {
                let op = |k: &mut crate::model::Key| {
                    transform(
                        k,
                        translate.unwrap_or([0.; 2]),
                        scale.unwrap_or([1.; 2]),
                        degrees.unwrap_or(0.),
                        pivot,
                    )
                };
                if let Some(f) = frame {
                    op(sample(p, &id, f)?)
                } else {
                    shape(p, &id)?.keys.values_mut().for_each(op)
                }
            }
            Split { id, index, t } => {
                let t = t.unwrap_or(0.5);
                ensure!(t > 0. && t < 1., "split t must be inside (0,1)");
                for k in shape(p, &id)?.keys.values_mut() {
                    split(k, index, t)?
                }
            }
            RemovePoint { id, index } => {
                for k in shape(p, &id)?.keys.values_mut() {
                    ensure!(index < k.points.len(), "invalid index");
                    k.points.remove(index);
                }
            }
            Smooth { id, frame } => {
                let k = sample(p, &id, frame)?;
                let n = k.points.len();
                for j in 0..n {
                    let h =
                        minus(k.points[(j + 1) % n].p, k.points[(j + n - 1) % n].p).map(|x| x / 6.);
                    k.points[j].o = h;
                    k.points[j].i = h.map(|x| -x);
                }
            }
            Stabilize {
                id,
                first,
                last,
                max_shift,
                strength,
                pinned,
            } => {
                p.range(first, last)?;
                stabilize(shape(p, &id)?, first, last, max_shift, strength, &pinned)?;
            }
            Style {
                id,
                frame,
                opacity,
                feather,
                hold,
            } => {
                let k = sample(p, &id, frame)?;
                if let Some(v) = opacity {
                    k.opacity = v
                }
                if let Some(v) = feather {
                    k.feather = v
                }
                if let Some(v) = hold {
                    k.hold = v
                }
            }
            Layer {
                id,
                channel,
                enabled,
                mode,
            } => {
                let (c, e, m) = if let Some(r) = p.rasters.iter_mut().find(|r| r.id == id) {
                    (&mut r.channel, &mut r.enabled, &mut r.mode)
                } else {
                    let s = shape(p, &id)?;
                    (&mut s.channel, &mut s.enabled, &mut s.mode)
                };
                if let Some(v) = channel {
                    *c = v
                }
                if let Some(v) = enabled {
                    *e = v
                }
                if let Some(v) = mode {
                    *m = v
                }
            }
            Lifetime { id, start, end } => {
                let s = shape(p, &id)?;
                s.start = start;
                s.end = end;
            }
            Order { id, index } => {
                ensure!(index < p.shapes.len(), "invalid layer index");
                let old = p
                    .shapes
                    .iter()
                    .position(|s| s.id == id)
                    .context("unknown shape")?;
                let s = p.shapes.remove(old);
                p.shapes.insert(index, s);
            }
            DeleteKey { id, frame } => {
                shape(p, &id)?
                    .keys
                    .remove(&frame)
                    .context("key not found")?;
            }
            Delete { id } => {
                let count = p.shapes.len() + p.rasters.len();
                p.shapes.retain(|s| s.id != id);
                p.rasters.retain(|r| r.id != id);
                ensure!(p.shapes.len() + p.rasters.len() < count, "unknown id {id}");
            }
            Brief { text } => p.brief = text,
        }
    }
    p.validate()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn movement(xs: &[f32]) -> Project {
        let mut keys = json!({});
        for (i, &x) in xs.iter().enumerate() {
            keys[(i + 1).to_string()] = json!({
                "points":[{"p":[x,0],"i":[-1,2],"o":[3,4]},
                          {"p":[x+5.,0]},{"p":[x+5.,6]}],
                "opacity":0.8, "feather":1.5
            });
        }
        serde_json::from_value(json!({
            "version":1,"revision":0,"width":200,"height":40,"fps":24,
            "first":1,"last":xs.len(),"shapes":[{"id":"car","keys":keys}]
        }))
        .unwrap()
    }

    fn edit(p: &Project) -> Value {
        json!({"op":"stabilize","id":"car","first":p.first,"last":p.last,
               "max_shift":1,"strength":1})
    }

    fn run(p: &mut Project, op: Value) -> Result<()> {
        apply(p, vec![serde_json::from_value(op)?])
    }

    #[test]
    fn stabilize_damps_alternating_jitter_without_lag_or_deformation() -> Result<()> {
        let mut p = movement(&[0., 5., 7., 13., 15., 20.]);
        let op = edit(&p);
        run(&mut p, op)?;
        let expected = movement(&[0., 4.25, 8., 12., 15.75, 20.]);
        assert_eq!(json!(p), json!(expected));
        Ok(())
    }

    #[test]
    fn stabilize_respects_pins_gaps_holds_and_lifetime() -> Result<()> {
        let mut p = movement(&[0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0., 1., 0.]);
        let shape = &mut p.shapes[0];
        shape.start = Some(2);
        shape.end = Some(12);
        shape.keys.get_mut(&4).unwrap().hold = true;
        shape.keys.remove(&9);
        let mut op = edit(&p);
        op["strength"] = json!(0.5);
        op["pinned"] = json!([7]);
        let mut expected = p.clone();
        for f in [3, 6, 11] {
            for pt in &mut expected.shapes[0].keys.get_mut(&f).unwrap().points {
                pt.p[0] += if f == 6 { -0.25 } else { 0.25 };
            }
        }
        run(&mut p, op)?;
        assert_eq!(json!(p), json!(expected));
        Ok(())
    }

    #[test]
    fn stabilize_protects_fast_pans_and_large_changes_including_neighbours() -> Result<()> {
        for xs in [[0., 30., 60., 90., 120.], [0., 0., 3., 0., 0.]] {
            let mut p = movement(&xs);
            let original = json!(p);
            let op = edit(&p);
            run(&mut p, op)?;
            assert_eq!(json!(p), original);
        }
        Ok(())
    }

    #[test]
    fn stabilize_rejects_bad_options_and_sparse_keys() {
        let mut p = movement(&[0., 1., 0.]);
        let before = json!(p);
        for (field, bad) in [
            ("first", json!(0)),
            ("max_shift", json!(0)),
            ("strength", json!(1.1)),
            ("pinned", json!([4])),
            ("pinned", json!([2])),
        ] {
            let mut op = edit(&p);
            op[field] = bad;
            assert!(run(&mut p, op).is_err());
            assert_eq!(json!(p), before);
        }
        p.shapes[0].keys.remove(&2);
        let op = edit(&p);
        assert!(run(&mut p, op).is_err());
    }
}
