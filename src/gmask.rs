//! Native Flame GMask Tracer setup writer (Module Mask, ASCII v4).
//! Geometry lives on the GMask shape channel. Each parent Axis is a stable
//! pivot at the first pose's centroid, in centered, y-up, pixel space.
mod scene;

use crate::model::{Key, Mode, Point, Project, Shape};
use anyhow::{Context, Result, ensure};
use std::io::{BufWriter, Write};
use std::path::Path;
use tempfile::NamedTempFile;

#[derive(Debug, serde::Serialize)]
pub struct Report {
    pub splines: usize,
    pub shape_keys: usize,
    pub skipped_rasters: usize,
    pub warnings: Vec<String>,
}

#[derive(Clone, Copy)]
struct Sample {
    frame: i32,
    value: f64,
    hold: bool,
}
fn scalar(w: &mut impl Write, name: &str, value: f64) -> Result<()> {
    channel(w, name, value, &[])
}

fn channel(w: &mut impl Write, name: &str, value: f64, samples: &[Sample]) -> Result<()> {
    writeln!(
        w,
        "\t\tChannel {name}\n\t\t\tExtrapolation constant\n\t\t\tValue {value}"
    )?;
    if !samples.is_empty() {
        writeln!(w, "\t\t\tSize {}\n\t\t\tKeyVersion 2", samples.len())?;
        for (i, key) in samples.iter().enumerate() {
            writeln!(
                w,
                "\t\t\tKey {i}\n\t\t\t\tFrame {}\n\t\t\t\tValue {}",
                key.frame, key.value
            )?;
            // Relative tangents are stored even on the linear setting.
            for (side, next) in [
                ("R", samples.get(i + 1)),
                ("L", i.checked_sub(1).map(|k| &samples[k])),
            ] {
                let (dx, dy) = match next {
                    Some(other) => (
                        (other.frame - key.frame) as f64 / 3.,
                        (other.value - key.value) / 3.,
                    ),
                    None => (if side == "R" { 0.25 } else { -0.25 }, 0.),
                };
                writeln!(
                    w,
                    "\t\t\t\t{side}Handle_dX {dx}\n\t\t\t\t{side}Handle_dY {dy}"
                )?;
            }
            if name.is_empty() && (i == 0 || i + 1 == samples.len()) {
                writeln!(w, "\t\t\t\tFrameLock yes\n\t\t\t\tDeleteLock yes")?;
            }
            if name == "shape" {
                writeln!(w, "\t\t\t\tValueLock yes")?
            }
            let order = if key.hold { "constant" } else { "linear" };
            writeln!(
                w,
                "\t\t\t\tCurveMode bezier\n\t\t\t\tCurveOrder {order}\n\t\t\t\tTangentMode smooth\n\t\t\t\tEnd"
            )?;
        }
    }
    writeln!(w, "\t\t\tUncollapsed\n\t\t\tEnd")?;
    Ok(())
}

fn origin(key: &Key) -> [f64; 2] {
    [0, 1]
        .map(|i| key.points.iter().map(|pt| pt.p[i] as f64).sum::<f64>() / key.points.len() as f64)
}

/// Flame stores tangent angle and radius. Unwrap against the last pose so
/// crossing the -180/180 seam doesn't make the curve take a full turn.
fn polar([x, y]: [f32; 2], prev: &mut f64) -> [f64; 2] {
    let (x, y) = (x as f64, -(y as f64));
    let r = x.hypot(y);
    if r > 0. {
        let angle = y.atan2(x).to_degrees();
        *prev = angle + 360. * ((*prev - angle) / 360.).round();
    }
    [*prev, r]
}

fn points(
    w: &mut impl Write,
    pt: &[Point],
    center: [f64; 2],
    first_id: usize,
    angles: &mut [[f64; 2]],
    tracked: bool,
    nested: bool,
) -> Result<()> {
    let pad = if nested { "\t\t\t\t" } else { "\t\t" };
    writeln!(w, "{pad}VertexCount {}", pt.len())?;
    for (p, prev) in pt.iter().zip(angles) {
        let data = if tracked {
            [0.; 6]
        } else {
            let [ia, ir] = polar(p.i, &mut prev[0]);
            let [oa, or] = polar(p.o, &mut prev[1]);
            [
                ia,
                ir,
                p.p[0] as f64 - center[0],
                center[1] - p.p[1] as f64,
                oa,
                or,
            ]
        };
        for v in data {
            writeln!(w, "{pad}PointData {v:.9}")?;
        }
    }
    writeln!(w, "{pad}IndexesCount {}", pt.len())?;
    for id in first_id..first_id + pt.len() {
        writeln!(w, "{pad}Indexes {id}")?;
    }
    Ok(())
}

fn opacity_keys(project: &Project, s: &Shape) -> Vec<Sample> {
    let lo = s.start.unwrap_or(project.first);
    let hi = s.end.unwrap_or(project.last);
    let mut keys = vec![];
    if lo > project.first {
        keys.push(Sample {
            frame: lo - 1,
            value: 100.,
            hold: true,
        })
    }
    for t in std::iter::once(lo)
        .chain(s.keys.range(lo..=hi).map(|(&f, _)| f))
        .chain([hi])
    {
        if keys.last().is_some_and(|k| k.frame == t) {
            continue;
        }
        let k = s.interpolate(t as f64).unwrap();
        keys.push(Sample {
            frame: t,
            value: (1. - k.opacity as f64) * 100.,
            hold: k.hold || t == hi,
        });
    }
    if hi < project.last {
        keys.push(Sample {
            frame: hi + 1,
            value: 100.,
            hold: true,
        })
    }
    keys
}
fn varying(w: &mut impl Write, name: &str, keys: &[Sample]) -> Result<()> {
    let value = keys[0].value;
    if keys.iter().all(|k| k.value == value) {
        scalar(w, name, value)
    } else {
        channel(w, name, value, keys)
    }
}

fn mask(w: &mut impl Write, p: &Project, s: &Shape, idx: usize, first_id: usize) -> Result<()> {
    let initial = s.keys.first_key_value().unwrap().1;
    let center = origin(initial);
    let token = |id: &str| {
        id.chars()
            .take(32)
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect::<String>()
    };
    let name = format!("rif_{}_{}_{}", idx + 1, token(&s.channel), token(&s.id));
    scene::axis(w, p, idx, center)?;
    scene::node(w, "GMask", &name, 5 + 2 * idx, None)?;
    let n = initial.points.len();
    let inv = if s.mode == Mode::Intersect {
        "yes"
    } else {
        "no"
    };
    writeln!(
        w,
        "\t\tInvert {inv}\n\t\tEnableKeyer no\n\t\tInvertKeyer no\n\t\tKeyerMode KEY_ALL_MULT\n\t\tKeyerInterpolation LINEAR\n\t\tLockSpline no"
    )?;
    // GradidentTupleSize is the spelling in the host file format.
    writeln!(
        w,
        "\t\tVertexCount {n}\n\t\tVertexTupleSize 6\n\t\tGradientCount 0\n\t\tGradidentTupleSize 2\n\t\tDegreeAngles yes\n\t\tGradientPointsMode FREE\n\t\tShapeAnimation yes\n\t\tCurrentShape"
    )?;
    let mut angles = vec![[0.; 2]; n];
    points(
        w,
        &initial.points,
        center,
        first_id,
        &mut angles,
        false,
        false,
    )?;
    writeln!(w, "\t\tShapes {}", s.keys.len())?;
    let mut times = Vec::new();
    let mut blur = Vec::new();
    for (i, (&frame, key)) in s.keys.iter().enumerate() {
        writeln!(
            w,
            "\t\t\tShape {i}\n\t\t\t\tFrame {frame}\n\t\t\t\tIndex {i}"
        )?;
        points(w, &key.points, center, first_id, &mut angles, false, true)?;
        times.push(Sample {
            frame,
            value: i as f64,
            hold: key.hold,
        });
        blur.push(Sample {
            frame,
            value: key.feather as f64,
            hold: key.hold,
        });
    }
    // Tracking offsets and gradient are separate shape records. Reuse the
    // vertex IDs for their zero-state, independent of the animated contour.
    writeln!(w, "\t\t\t\tInterpolationType 0\n\t\tCurrentShape")?;
    points(
        w,
        &initial.points,
        center,
        first_id,
        &mut angles,
        true,
        false,
    )?;
    writeln!(
        w,
        "\t\tShapes 0\n\t\tInterpolationType 0\n\t\tCurrentShape\n\t\tValueCount 0\n\t\tShapes 0\n\t\tInterpolationType 0"
    )?;
    scene::settings(w)?;
    scalar(w, "spline", 0.)?;
    scalar(w, "track_spline", 0.)?;
    scalar(w, "softness", 0.)?;
    channel(w, "shape", 0., &times)?;
    scalar(w, "track_shape", 0.)?;
    scalar(w, "gradient", 0.)?;
    scalar(
        w,
        "color",
        if matches!(s.mode, Mode::Subtract | Mode::Intersect) {
            0.
        } else {
            100.
        },
    )?;
    varying(w, "transparency", &opacity_keys(p, s))?;
    scalar(w, "intensity", 1.)?;
    scalar(w, "smoothing", 50.)?;
    varying(w, "blur", &blur)?;
    scalar(w, "tolerance", 0.01)?;
    for ch in [
        "tracer/analysis",
        "tracer/bg_softness",
        "tracer/fg_softness",
        "tracer/blur",
        "tracer/shrink",
        "tracer/dilate",
        "motion_warp/smoothing",
        "motion_warp/frames",
    ] {
        scalar(w, ch, 0.)?;
    }
    writeln!(w, "\t\tChannelEnd")?;
    scene::trackable(w, true)?;
    writeln!(
        w,
        "\t\tDistortable\n\t\t\tDistortableNbReferences 0\n\t\t\tDistortableOpts 2\n\t}}\nEnd"
    )?;
    Ok(())
}

pub fn export(p: &Project, path: &Path, filter: Option<&str>) -> Result<Report> {
    p.validate()?;
    ensure!(!path.try_exists()?, "choose a new .mask destination");
    let channels = p.channels();
    let selected = |c: &str| filter.is_none_or(|f| f == c);
    let shapes: Vec<_> = channels
        .iter()
        .filter(|c| selected(c))
        .flat_map(|c| {
            p.shapes
                .iter()
                .filter(move |s| s.enabled && &s.channel == c)
        })
        .collect();
    ensure!(
        !shapes.is_empty(),
        "no enabled vector shapes in selection. Trace a raster or select a vector channel"
    );
    let mut warnings = vec![];
    let skipped_rasters = p
        .rasters
        .iter()
        .filter(|r| r.enabled && selected(&r.channel))
        .count();
    if skipped_rasters > 0 {
        warnings.push("Raster mattes omitted. Use trace to generate splines or export .py for EXR references.".into());
    }
    if shapes.iter().any(|s| s.channel != shapes[0].channel) {
        warnings.push("Multiple channels share one Tracer stack. Export each channel separately to isolate holdouts.".into());
    }
    if shapes.iter().any(|s| s.mode == Mode::Xor) {
        warnings
            .push("XOR exports as white splines. Rebuild the exclusive overlap in Flame.".into());
    }
    if shapes.iter().any(|s| s.mode == Mode::Intersect) {
        warnings.push(
            "Intersections use inverted black masks. Check overlaps and animated opacity in Flame."
                .into(),
        );
    }
    if shapes
        .iter()
        .any(|s| s.keys.values().any(|k| k.feather > 0.))
    {
        warnings.push("GMask blur approximates feather. Compare with reference EXRs.".into());
    }
    let mut tmp = NamedTempFile::new_in(path.parent().context("missing output directory")?)?;
    {
        let mut w = BufWriter::new(&mut tmp);
        let date = chrono::DateTime::<chrono::Utc>::from(std::time::SystemTime::now())
            .format("%a %b %e %T %Y")
            .to_string();
        scene::begin(&mut w, p, &date, shapes.len())?;
        let mut first_id = 1;
        for (i, s) in shapes.iter().enumerate() {
            mask(&mut w, p, s, i, first_id)?;
            first_id += s.keys.first_key_value().unwrap().1.points.len();
        }
        scene::end(&mut w, p, &date, shapes.len())?;
        w.flush()?;
    }
    tmp.persist_noclobber(path)?;
    Ok(Report {
        splines: shapes.len(),
        shape_keys: shapes.iter().map(|s| s.keys.len()).sum(),
        skipped_rasters,
        warnings,
    })
}
