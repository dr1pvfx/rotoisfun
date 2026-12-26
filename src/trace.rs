//! Follow clockwise foreground cell edges and resample the largest exterior.
//! Preserve winding and choose the cyclic phase closest to the previous key.
use crate::{media, model::*};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

type Vertex = (u32, u32);
fn contour(v: &[f32], w: u32, h: u32, threshold: f32) -> Result<Vec<V>> {
    let mut edges: HashMap<Vertex, Vec<Vertex>> = HashMap::new();
    let mut count = 0;
    let on = |x: u32, y: u32| v[(y * w + x) as usize] >= threshold;
    for y in 0..h {
        for x in 0..w {
            if !on(x, y) {
                continue;
            }
            let mut add = |a, b| {
                edges.entry(a).or_default().push(b);
                count += 1
            };
            if y == 0 || !on(x, y - 1) {
                add((x, y), (x + 1, y))
            }
            if x + 1 == w || !on(x + 1, y) {
                add((x + 1, y), (x + 1, y + 1))
            }
            if y + 1 == h || !on(x, y + 1) {
                add((x + 1, y + 1), (x, y + 1))
            }
            if x == 0 || !on(x - 1, y) {
                add((x, y + 1), (x, y))
            }
            ensure!(
                count <= 2_000_000,
                "too many edge pixels, clean the mask first"
            );
        }
    }
    let mut best = vec![];
    let mut area = 0i64;
    let mut starts: Vec<_> = edges.keys().copied().collect();
    starts.sort_unstable();
    for start in starts {
        while !edges[&start].is_empty() {
            let mut poly = vec![];
            let mut sum = 0;
            let mut prev = None;
            let mut a = start;
            loop {
                poly.push([a.0 as f32, a.1 as f32]);
                let options = edges.get_mut(&a).context("open mask boundary")?;
                if options.len() == 2
                    && let Some((x, y)) = prev
                {
                    let b = options[0];
                    let cross = (a.0 as i64 - x) * (b.1 as i64 - a.1 as i64)
                        - (a.1 as i64 - y) * (b.0 as i64 - a.0 as i64);
                    if cross > 0i64 {
                        options.swap(0, 1)
                    }
                }
                let b = options.pop().context("open boundary")?;
                sum += a.0 as i64 * b.1 as i64 - a.1 as i64 * b.0 as i64;
                prev = Some((a.0 as i64, a.1 as i64));
                a = b;
                if a == start {
                    break;
                }
            }
            if sum > area {
                area = sum;
                best = poly
            }
        }
    }
    ensure!(!best.is_empty(), "no foreground at threshold {threshold}");
    Ok(best)
}

fn resample(poly: &[V], n: usize, prev: Option<&Key>) -> Vec<Point> {
    // Every grid edge has unit length.
    let mut points: Vec<_> = (0..n)
        .map(|j| {
            let t = j as f64 * poly.len() as f64 / n as f64;
            let a = t.floor() as usize;
            Point {
                p: mix(poly[a], poly[(a + 1) % poly.len()], t.fract() as f32),
                ..Default::default()
            }
        })
        .collect();
    if let Some(last) = prev {
        let best = (0..n)
            .min_by_key(|offset| {
                last.points
                    .iter()
                    .enumerate()
                    .map(|(i, a)| {
                        let [x, y] = minus(a.p, points[(i + offset) % n].p);
                        (x * x + y * y) as f64
                    })
                    .sum::<f64>()
                    .to_bits()
            })
            .unwrap();
        points.rotate_left(best);
    }
    points
}
pub fn trace(p: &mut Project, req: &crate::api::Trace) -> Result<Value> {
    let src = p
        .rasters
        .iter()
        .find(|r| r.id == req.raster)
        .context("unknown raster")?;
    let first = req.first.unwrap_or(src.first);
    let last = req.last.unwrap_or(src.last);
    p.range(first, last)?;
    ensure!(first >= src.first && last <= src.last, "outside mask range");
    ensure!(
        (3..=1024).contains(&req.points)
            && req.step > 0
            && req.threshold > 0.
            && req.threshold <= 1.,
        "expected 3..1024 points, step >=1, threshold in (0,1]"
    );
    let mut keys = BTreeMap::new();
    for f in (first..last).step_by(req.step as usize).chain([last]) {
        let mask = media::mask(p, src, f)?;
        let poly = contour(&mask, p.width, p.height, req.threshold)
            .with_context(|| format!("tracing frame {f}"))?;
        let points = resample(&poly, req.points, keys.last_key_value().map(|(_, k)| k));
        keys.insert(
            f,
            Key {
                points,
                opacity: 1.,
                feather: 0.,
                hold: false,
            },
        );
    }
    let report =
        json!({"id":req.id,"keys":keys.len(),"points":req.points,"scope":"largest exterior only"});
    p.shapes.push(Shape {
        id: req.id.clone(),
        channel: req.channel.clone().unwrap_or_else(|| src.channel.clone()),
        enabled: true,
        mode: Mode::Add,
        start: Some(first),
        end: Some(last),
        keys,
    });
    if req.mute_raster {
        p.rasters
            .iter_mut()
            .find(|r| r.id == req.raster)
            .unwrap()
            .enabled = false
    }
    p.validate()?;
    Ok(report)
}
