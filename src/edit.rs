use crate::{media, model::*, store};
use anyhow::{Context, Result, ensure};
use schemars::JsonSchema;
use serde::Deserialize;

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
