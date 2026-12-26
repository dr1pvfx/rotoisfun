use anyhow::{Context, Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Project {
    pub version: u32,
    pub revision: u64,
    pub width: u32,
    pub height: u32,
    pub first: i32,
    pub last: i32,
    pub fps: f64,
    pub source: Option<String>,
    #[serde(default)]
    pub brief: String,
    #[serde(default)]
    pub rasters: Vec<Raster>,
    #[serde(default)]
    pub shapes: Vec<Shape>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Add,
    Subtract,
    Intersect,
    Xor,
}
fn yes() -> bool {
    true
}
fn one() -> f32 {
    1.
}
fn main_channel() -> String {
    "main".into()
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Raster {
    pub id: String,
    #[serde(default = "main_channel")]
    pub channel: String,
    #[serde(default)]
    pub mode: Mode,
    #[serde(default = "yes")]
    pub enabled: bool,
    pub first: i32,
    pub last: i32,
    /// Local still or frame sequence, using project frame numbers.
    pub source: String,
    /// alpha, luma, red, green or blue
    pub component: String,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Shape {
    pub id: String,
    #[serde(default = "main_channel")]
    pub channel: String,
    #[serde(default)]
    pub mode: Mode,
    #[serde(default = "yes")]
    pub enabled: bool,
    pub start: Option<i32>,
    pub end: Option<i32>,
    /// Map from decimal frame numbers to keys, stable point order across time.
    #[serde(deserialize_with = "frame_map")]
    pub keys: BTreeMap<i32, Key>,
}
#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Key {
    pub points: Vec<Point>,
    #[serde(default = "one")]
    pub opacity: f32,
    #[serde(default)]
    pub feather: f32,
    #[serde(default)]
    pub hold: bool,
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Point {
    /// Position in full resolution pixels, origin top left.
    pub p: [f32; 2],
    /// Incoming handle offset relative to p.
    #[serde(default)]
    pub i: [f32; 2],
    /// Outgoing handle offset relative to p.
    #[serde(default)]
    pub o: [f32; 2],
}

pub type V = [f32; 2];
pub fn plus(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1]]
}
pub fn minus(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1]]
}
pub fn mix(a: V, b: V, t: f32) -> V {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}
impl Shape {
    pub fn at(&self, time: f64) -> Option<Key> {
        if !self.enabled
            || self.start.is_some_and(|s| time < s as f64 - 0.5)
            || self.end.is_some_and(|e| time >= e as f64 + 0.5)
        {
            return None;
        }
        self.interpolate(time)
    }
    pub fn interpolate(&self, time: f64) -> Option<Key> {
        let f = time.floor() as i32;
        let Some((&lo, a)) = self.keys.range(..=f).next_back() else {
            return self.keys.first_key_value().map(|(_, k)| k.clone());
        };
        if a.hold || time == lo as f64 {
            return Some(a.clone());
        }
        let Some((&hi, b)) = self
            .keys
            .range((std::ops::Bound::Excluded(f), std::ops::Bound::Unbounded))
            .next()
        else {
            return Some(a.clone());
        };
        let t = ((time - lo as f64) / (hi as f64 - lo as f64)) as f32;
        Some(Key {
            points: a
                .points
                .iter()
                .zip(&b.points)
                .map(|(x, y)| Point {
                    p: mix(x.p, y.p, t),
                    i: mix(x.i, y.i, t),
                    o: mix(x.o, y.o, t),
                })
                .collect(),
            opacity: a.opacity + (b.opacity - a.opacity) * t,
            feather: a.feather + (b.feather - a.feather) * t,
            hold: false,
        })
    }
}
impl Project {
    pub fn channels(&self) -> Vec<String> {
        let mut seen = HashSet::new();
        self.rasters
            .iter()
            .map(|r| &r.channel)
            .chain(self.shapes.iter().map(|s| &s.channel))
            .filter(|&c| seen.insert(c))
            .cloned()
            .collect()
    }
    pub fn range(&self, first: i32, last: i32) -> Result<()> {
        ensure!(
            self.first <= first && first <= last && last <= self.last,
            "frame range {first}..{last} outside {}..{}",
            self.first,
            self.last
        );
        Ok(())
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.version == 1,
            "unsupported .roto version {}",
            self.version
        );
        ensure!(self.revision < 9_007_199_254_740_991, "revision overflow");
        ensure!(
            (1..=32768).contains(&self.width)
                && (1..=32768).contains(&self.height)
                && self.width * self.height <= 134_217_728,
            "invalid dimensions or >128 megapixels"
        );
        ensure!(
            self.first >= -10_000_000
                && self.last <= 10_000_000
                && self.last >= self.first
                && self.last - self.first <= 1_000_000,
            "invalid frame range"
        );
        ensure!(self.fps > 0. && self.fps <= 10000., "invalid fps");
        let mut ids = HashSet::new();
        for (id, c) in self
            .rasters
            .iter()
            .map(|r| (&r.id, &r.channel))
            .chain(self.shapes.iter().map(|s| (&s.id, &s.channel)))
        {
            ensure!(
                !id.trim().is_empty()
                    && id.chars().count() <= 128
                    && !id.chars().any(char::is_control)
                    && ids.insert(id),
                "invalid or duplicate id {id:?}"
            );
            ensure!(
                !c.is_empty()
                    && c.len() <= 240
                    && !c.eq_ignore_ascii_case("alpha")
                    && !c.as_bytes()[0].is_ascii_digit()
                    && c.chars().all(|v| v == '_' || v.is_ascii_alphanumeric()),
                "invalid or reserved channel {c:?}"
            );
        }
        for r in &self.rasters {
            self.range(r.first, r.last)?;
            ensure!(
                !r.source.is_empty()
                    && matches!(
                        r.component.as_str(),
                        "alpha" | "luma" | "red" | "green" | "blue"
                    ),
                "invalid raster {}",
                r.id
            );
        }
        for s in &self.shapes {
            self.range(s.start.unwrap_or(self.first), s.end.unwrap_or(self.last))?;
            let n = s
                .keys
                .first_key_value()
                .with_context(|| format!("{} needs a key", s.id))?
                .1
                .points
                .len();
            ensure!((3..=4096).contains(&n), "{} requires 3..4096 points", s.id);
            for (f, k) in &s.keys {
                self.range(*f, *f)?;
                ensure!(
                    k.points.len() == n,
                    "{} needs {n} points on every key (frame {f})",
                    s.id
                );
                ensure!(
                    (0.0..=1.).contains(&k.opacity) && (0.0..=4096.).contains(&k.feather),
                    "invalid opacity or feather on {} at {f}",
                    s.id
                );
                ensure!(
                    k.points.iter().all(|p| p
                        .p
                        .iter()
                        .chain(&p.i)
                        .chain(&p.o)
                        .all(|x| x.abs() <= 1_000_000.)),
                    "invalid coordinates on {} at {f}",
                    s.id
                );
            }
        }
        Ok(())
    }
}

// Internally tagged edit enums buffer maps as string-keyed Serde content.
// Parse keys explicitly so direct file reads and nested MCP edits agree.
fn frame_map<'de, D: serde::Deserializer<'de>>(d: D) -> Result<BTreeMap<i32, Key>, D::Error> {
    use serde::de::Error;
    BTreeMap::<String, Key>::deserialize(d)?
        .into_iter()
        .map(|(frame, key)| {
            let n = frame.parse::<i32>().map_err(D::Error::custom)?;
            if n.to_string() != frame {
                return Err(D::Error::custom("use unpadded integer key times"));
            }
            Ok((n, key))
        })
        .collect()
}
