//! CPU scan conversion. Each Rayon job owns a row of one matte. Reuse row scratch
//! across splines, so a long shape stack never allocates a plane per spline.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use exr::prelude::{AnyChannel, AnyChannels, Encoding, FlatSamples, Image, WritableImage, f16};
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use rayon::prelude::*;

use crate::{
    media,
    model::{Key, Mode, Project},
};

pub struct Frame {
    pub alpha: Vec<f32>,
    pub channels: BTreeMap<String, Vec<f32>>,
    width: u32,
    height: u32,
}

impl Frame {
    pub fn plane(&self, channel: &str) -> Result<&[f32]> {
        match channel {
            "alpha" => Ok(&self.alpha),
            name => self
                .channels
                .get(name)
                .map(Vec::as_slice)
                .with_context(|| format!("unknown matte channel {name:?}")),
        }
    }

    /// Straight white, with a linear 16-bit coverage channel.
    pub fn png(&self, path: &Path, channel: &str) -> Result<()> {
        let plane = self.plane(channel)?;
        let mut pixels = vec![u16::MAX; plane.len() * 4];
        pixels
            .par_chunks_exact_mut(4)
            .zip(plane)
            .for_each(|(rgba, a)| {
                rgba[3] = (a * 65535.0 + 0.5) as u16;
            });
        let image =
            image::ImageBuffer::<image::Rgba<u16>, _>::from_raw(self.width, self.height, pixels)
                .context("invalid PNG dimensions")?;
        let mut file = BufWriter::new(File::create(path)?);
        image.write_with_encoder(PngEncoder::new_with_quality(
            &mut file,
            CompressionType::Fast,
            FilterType::Up,
        ))?;
        file.flush()?;
        Ok(())
    }

    /// One flat part containing premultiplied white RGBA and named alpha planes.
    pub fn exr(&self, path: &Path) -> Result<()> {
        self.write_exr(path, &self.alpha, true)
    }

    pub fn exr_channel(&self, path: &Path, channel: &str) -> Result<()> {
        self.write_exr(path, self.plane(channel)?, false)
    }

    fn write_exr(&self, path: &Path, alpha: &[f32], split: bool) -> Result<()> {
        let half = |values: &[f32]| {
            FlatSamples::F16(values.par_iter().map(|&v| f16::from_f32(v)).collect())
        };
        let matte = half(alpha);
        let mut channels = exr::prelude::SmallVec::new();
        for name in ["R", "G", "B"] {
            channels.push(AnyChannel::new(name, matte.clone()));
        }
        channels.push(AnyChannel::new("A", matte));
        if split {
            for (name, plane) in &self.channels {
                channels.push(AnyChannel::new(format!("{name}.A").as_str(), half(plane)));
            }
        }
        Image::from_encoded_channels(
            (self.width as usize, self.height as usize),
            Encoding::SMALL_LOSSLESS,
            AnyChannels::sort(channels),
        )
        .write()
        .to_file(path)?;
        Ok(())
    }
}

/// Shutter is centered on the sample time and measured in source frames.
/// Composite at each subframe *before* temporal integration, including the
/// union of the finished channels. Otherwise overlapping blurred objects ghost.
pub fn render(project: &Project, frame: f64, samples: u32, shutter: f64) -> Result<Frame> {
    project.validate()?;
    ensure!(
        frame.is_finite() && (project.first as f64..=project.last as f64).contains(&frame),
        "frame outside project range"
    );
    ensure!(
        (1..=256).contains(&samples),
        "expected 1 to 256 temporal samples"
    );
    ensure!(
        shutter.is_finite() && shutter >= 0.0,
        "shutter must be finite and nonnegative"
    );
    let width = project.width as usize;
    let count = width * project.height as usize;
    let names = project.channels();
    ensure!(
        count <= (512 << 20) / (names.len() + 1),
        "matte planes exceed 2 GiB per frame"
    );
    // Soft mattes already contain exposure and fine detail. Decode once, hold
    // through the shutter and put vector corrections above the raster stack.
    let mut bases: BTreeMap<&str, Vec<f32>> = BTreeMap::new();
    let center = frame.round() as i32;
    for r in &project.rasters {
        if !r.enabled || !(r.first..=r.last).contains(&center) {
            continue;
        }
        let plane = media::mask(project, r, center)?;
        ensure!(plane.len() == count, "incorrect raster size for {}", r.id);
        let base = bases.entry(&r.channel).or_insert_with(|| vec![0.0; count]);
        base.par_iter_mut().zip(&plane).for_each(|(b, &a)| {
            *b = blend(&r.mode, a, *b);
        });
    }
    let mut output = Frame {
        width: project.width,
        height: project.height,
        alpha: vec![0.0; count],
        channels: names
            .into_iter()
            .map(|name| (name, vec![0.0; count]))
            .collect(),
    };
    let samples = if shutter == 0.0
        || project
            .shapes
            .iter()
            .all(|s| s.keys.len() == 1 && s.start.is_none() && s.end.is_none())
    {
        1
    } else {
        samples
    };
    let weight = 1.0 / samples as f32;
    let mut scratch_alpha = if samples > 1 {
        vec![0.0; count]
    } else {
        Vec::new()
    };
    for sample in 0..samples {
        let offset = ((sample as f64 + 0.5) / samples as f64 - 0.5) * shutter;
        let time = (frame + offset).clamp(project.first as f64, project.last as f64);
        let composite = if samples == 1 {
            &mut output.alpha
        } else {
            scratch_alpha.fill(0.0);
            &mut scratch_alpha
        };
        for (name, channel) in &mut output.channels {
            let paths: Vec<_> = project
                .shapes
                .iter()
                .filter(|s| s.channel == *name)
                .filter_map(|s| Some(Contour::new(&s.mode, s.at(time)?, width)))
                .collect();
            let base = bases.get(name.as_str());
            if paths.is_empty() && base.is_none() {
                continue;
            }
            channel
                .par_chunks_mut(width)
                .zip(composite.par_chunks_mut(width))
                .enumerate()
                .for_each_init(
                    || Row::new(width),
                    |row, (y, (dst, combined))| {
                        if let Some(base) = base {
                            row.stack.copy_from_slice(&base[y * width..(y + 1) * width]);
                        } else {
                            row.stack.fill(0.0);
                        }
                        for path in &paths {
                            row.apply(path, y as f32);
                        }
                        for ((value, union), &a) in dst.iter_mut().zip(combined).zip(&row.stack) {
                            *value = (*value + weight * a).min(1.0);
                            *union += a * (1.0 - *union);
                        }
                    },
                );
        }
        if samples > 1 {
            output
                .alpha
                .par_iter_mut()
                .zip(&scratch_alpha)
                .for_each(|(dst, &a)| {
                    *dst = (*dst + weight * a).min(1.0);
                });
        }
    }
    Ok(output)
}

type V = [f32; 2];

struct Contour<'a> {
    mode: &'a Mode,
    opacity: f32,
    radius: f32,
    left: usize,
    right: usize,
    top: f32,
    bottom: f32,
    edges: Vec<[V; 2]>,
}

impl<'a> Contour<'a> {
    fn new(mode: &'a Mode, key: Key, width: usize) -> Self {
        let mut edges = Vec::new();
        let points = &key.points;
        for (a, b) in points.iter().zip(points.iter().cycle().skip(1)) {
            let c = [a.p[0] + a.o[0], a.p[1] + a.o[1]];
            let d = [b.p[0] + b.i[0], b.p[1] + b.i[1]];
            flatten(&mut edges, [a.p, c, d, b.p], 0);
        }
        let (mut left, mut right) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut top, mut bottom) = (left, right);
        // Every endpoint of the cyclic path is also the next span's start.
        for [[x, y], _] in &edges {
            left = left.min(*x);
            right = right.max(*x);
            top = top.min(*y);
            bottom = bottom.max(*y);
        }
        let radius = key.feather * 0.5;
        Self {
            mode,
            opacity: key.opacity,
            radius,
            edges,
            left: ((left - radius).floor() as usize).min(width),
            right: ((right + radius).ceil() as usize).min(width),
            top: top - radius,
            bottom: bottom + radius,
        }
    }
}

fn mid(a: V, b: V) -> V {
    [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]
}

// Adaptive de Casteljau subdivision. Distance to the finite chord also handles
// a curve that folds back along its chord, or starts and ends at the same point.
fn flatten(out: &mut Vec<[V; 2]>, [a, b, c, d]: [V; 4], depth: u8) {
    let dx = d[0] - a[0];
    let dy = d[1] - a[1];
    let len2 = dx * dx + dy * dy;
    let flat = |p: V| {
        let x = p[0] - a[0];
        let y = p[1] - a[1];
        let u = if len2 == 0.0 {
            0.0
        } else {
            ((x * dx + y * dy) / len2).clamp(0.0, 1.0)
        };
        (x - u * dx).powi(2) + (y - u * dy).powi(2) <= (1.0 / 32.0) * (1.0 / 32.0)
    };
    if depth == 15 || (flat(b) && flat(c)) {
        if a != d {
            out.push([a, d]);
        }
    } else {
        let ab = mid(a, b);
        let bc = mid(b, c);
        let cd = mid(c, d);
        let e = mid(ab, bc);
        let f = mid(bc, cd);
        let m = mid(e, f);
        flatten(out, [a, ab, e, m], depth + 1);
        flatten(out, [m, f, cd, d], depth + 1);
    }
}

const AA: usize = 8;
struct Row {
    stack: Vec<f32>,
    mask: Vec<f32>,
    distance2: Vec<f32>,
    scans: [Vec<f32>; AA],
}

impl Row {
    fn new(width: usize) -> Self {
        Self {
            stack: vec![0.0; width],
            mask: vec![0.0; width],
            distance2: vec![0.0; width],
            scans: Default::default(),
        }
    }

    fn apply(&mut self, path: &Contour<'_>, y: f32) {
        let x = path.left..path.right;
        let intersects = matches!(path.mode, Mode::Intersect);
        if x.is_empty() || y >= path.bottom || y + 1.0 <= path.top || path.opacity == 0.0 {
            if intersects {
                self.stack.fill(0.0);
            }
            return;
        }
        if intersects {
            self.stack[..x.start].fill(0.0);
            self.stack[x.end..].fill(0.0);
        }
        let mask = &mut self.mask[x.clone()];
        mask.fill(0.0);
        let halo = path.radius + 0.5;
        if path.radius > 0.0 {
            self.distance2[x.clone()].fill(halo * halo);
        }
        for &[a, b] in &path.edges {
            let (lo, hi) = if a[1] <= b[1] { (a, b) } else { (b, a) };
            if lo[1] >= y + 1.0 + path.radius || hi[1] <= y - path.radius {
                continue;
            }
            if path.radius > 0.0 {
                distance_band(&mut self.distance2, y + 0.5, lo, hi, halo);
            }
            if lo[1] == hi[1] || lo[1] >= y + 1.0 || hi[1] <= y {
                continue;
            }
            let slope = (hi[0] - lo[0]) / (hi[1] - lo[1]);
            for (sub, xs) in self.scans.iter_mut().enumerate() {
                let v = y + (sub as f32 + 0.5) / AA as f32;
                // Half-open intervals count a shared vertex only once.
                if v >= lo[1] && v < hi[1] {
                    xs.push(lo[0] + (v - lo[1]) * slope - x.start as f32);
                }
            }
        }
        for xs in &mut self.scans {
            xs.sort_unstable_by(f32::total_cmp);
            for pair in xs.chunks_exact(2) {
                span(mask, pair[0], pair[1]);
            }
            xs.clear();
        }
        if path.radius > 0.0 {
            for (coverage, &d2) in mask.iter_mut().zip(&self.distance2[x.clone()]) {
                if d2 < halo * halo {
                    let distance = if *coverage == 0.0 {
                        -d2.sqrt()
                    } else if *coverage >= 1.0 {
                        d2.sqrt()
                    } else {
                        *coverage - 0.5
                    };
                    *coverage = feather(distance, path.radius);
                }
            }
        }
        for (dst, coverage) in self.stack[x].iter_mut().zip(mask) {
            let a = (*coverage * path.opacity).clamp(0.0, 1.0);
            *dst = blend(path.mode, a, *dst);
        }
    }
}

fn blend(mode: &Mode, a: f32, b: f32) -> f32 {
    match mode {
        Mode::Add => a + b * (1.0 - a),
        Mode::Subtract => b * (1.0 - a),
        Mode::Intersect => b * a,
        Mode::Xor => a * (1.0 - b) + b * (1.0 - a),
    }
}

// Evaluate horizontal coverage analytically. Interior runs have constant weight.
fn span(row: &mut [f32], left: f32, right: f32) {
    let left = left.max(0.0);
    let right = right.min(row.len() as f32);
    if right <= left {
        return;
    }
    let i = left as usize;
    let j = right as usize;
    let weight = 1.0 / AA as f32;
    if i == j {
        row[i] += (right - left) * weight;
        return;
    }
    row[i] += (1.0 - (left - i as f32)) * weight;
    for v in &mut row[i + 1..j] {
        *v += weight;
    }
    if j < row.len() {
        row[j] += (right - j as f32) * weight;
    }
}

// Only evaluate distance inside the edge's clipped halo on this row. This
// includes off-plate edges, so a passing shape does not soften at the crop.
fn distance_band(distances: &mut [f32], y: f32, a: V, b: V, radius: f32) {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let x_at = |v: f32| a[0] + dx * ((v - a[1]) / dy).clamp(0.0, 1.0);
    let (left, right) = if dy == 0.0 {
        (a[0], b[0])
    } else {
        (x_at(y - radius), x_at(y + radius))
    };
    let start = (left.min(right) - radius) as usize;
    let end = ((right.max(left) + radius).ceil() as usize).min(distances.len());
    if start >= end {
        return;
    }
    let inv = 1.0 / (dx * dx + dy * dy);
    let v = y - a[1];
    for (x, d) in distances[start..end].iter_mut().enumerate() {
        let u = (x + start) as f32 + 0.5 - a[0];
        let t = ((u * dx + v * dy) * inv).clamp(0.0, 1.0);
        *d = d.min((u - t * dx).powi(2) + (v - t * dy).powi(2));
    }
}

// Average a smoothstep over the pixel footprint along the edge normal.
fn feather(distance: f32, radius: f32) -> f32 {
    let r = f64::from(radius);
    let integral = |x: f64| {
        if x <= -r {
            0.0
        } else if x >= r {
            x
        } else {
            let t = (x + r) / (2.0 * r);
            r * t * t * t * (2.0 - t)
        }
    };
    let d = f64::from(distance);
    (integral(d + 0.5) - integral(d - 0.5)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Point, Raster, Shape};
    use exr::prelude::read_first_flat_layer_from_file;

    fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Key {
        Key {
            points: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                .map(|p| Point {
                    p,
                    ..Point::default()
                })
                .to_vec(),
            opacity: 1.0,
            feather: 0.0,
            hold: false,
        }
    }

    fn shape(id: &str, channel: &str, mode: Mode, key: Key) -> Shape {
        Shape {
            id: id.into(),
            channel: channel.into(),
            mode,
            enabled: true,
            start: None,
            end: None,
            keys: BTreeMap::from([(1, key)]),
        }
    }

    fn project(shapes: Vec<Shape>) -> Project {
        Project {
            version: 1,
            revision: 0,
            width: 16,
            height: 8,
            first: 1,
            last: 3,
            fps: 24.0,
            brief: String::new(),
            source: None,
            shapes,
            rasters: vec![],
        }
    }

    #[test]
    fn subpixel_edges_offscreen_clipping_and_curved_handles() -> Result<()> {
        let p = project(vec![shape(
            "one",
            "body",
            Mode::Add,
            rect(-3.0, 1.5, 4.25, 4.5),
        )]);
        let frame = render(&p, 2.0, 1, 0.0)?;
        assert_eq!(frame.alpha[16], 0.5);
        assert_eq!(frame.alpha[16 + 4], 0.125);
        assert_eq!(frame.alpha.iter().sum::<f32>(), 4.25 * 3.0);

        let mut key = rect(1.0, 5.0, 7.0, 7.0);
        key.points[0].o = [0.0, -4.0];
        key.points[1].i = [0.0, -4.0];
        let p = project(vec![shape("arc", "body", Mode::Add, key)]);
        let frame = render(&p, 1.0, 1, 0.0)?;
        assert_eq!(frame.alpha[16 + 3], 0.0);
        assert_eq!(frame.alpha[3 * 16 + 3], 1.0);
        Ok(())
    }

    #[test]
    fn feather_preserves_a_soft_edge_off_and_on_the_plate() -> Result<()> {
        let mut key = rect(-8.0, -8.0, 4.0, 20.0);
        key.feather = 4.0;
        let p = project(vec![shape("one", "body", Mode::Add, key)]);
        let frame = render(&p, 2.0, 1, 0.0)?;
        let row = &frame.alpha[..16];
        assert_eq!(row[0], 1.0);
        assert!(row[2] > row[3] && row[3] > row[4] && row[4] > row[5]);
        assert!(row[5] > 0.0 && row[6] == 0.0);
        assert!((row.iter().sum::<f32>() - 4.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn holdouts_stay_in_their_channel_and_intersection_clears_outside() -> Result<()> {
        let p = project(vec![
            shape("body", "person", Mode::Add, rect(0.0, 0.0, 12.0, 8.0)),
            shape(
                "window",
                "person",
                Mode::Intersect,
                rect(3.0, 1.0, 9.0, 7.0),
            ),
            shape("gap", "person", Mode::Subtract, rect(6.0, 0.0, 9.0, 8.0)),
            shape("hand", "other", Mode::Add, rect(6.0, 0.0, 9.0, 8.0)),
            shape("fingers", "other", Mode::Xor, rect(8.0, 0.0, 11.0, 8.0)),
        ]);
        let frame = render(&p, 1.0, 1, 0.0)?;
        assert_eq!(frame.channels["person"].iter().sum::<f32>(), 18.0);
        assert_eq!(frame.channels["other"].iter().sum::<f32>(), 32.0);
        assert_eq!(frame.alpha.iter().sum::<f32>(), 50.0);
        Ok(())
    }

    #[test]
    fn shutter_integrates_after_compositing() -> Result<()> {
        let mut s = shape("one", "one", Mode::Add, rect(0.0, 0.0, 2.0, 8.0));
        s.keys.insert(3, rect(8.0, 0.0, 10.0, 8.0));
        let p = project(vec![
            s.clone(),
            Shape {
                id: "two".into(),
                channel: "two".into(),
                ..s
            },
        ]);
        let frame = render(&p, 2.0, 2, 1.0)?;
        assert_eq!(&frame.alpha[2..8], &[0.0, 0.5, 0.5, 0.5, 0.5, 0.0]);
        assert_eq!(frame.alpha, frame.channels["one"]);
        assert!(render(&p, 2.0, 0, 1.0).is_err());
        Ok(())
    }

    #[test]
    fn soft_alpha_precedes_vector_corrections() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("soft.png");
        image::RgbaImage::from_pixel(16, 8, image::Rgba([255, 255, 255, 64])).save(&source)?;
        let mut p = project(vec![shape(
            "gap",
            "main",
            Mode::Subtract,
            rect(0.0, 0.0, 2.0, 8.0),
        )]);
        p.rasters.push(Raster {
            id: "hair".into(),
            channel: "main".into(),
            enabled: true,
            mode: Mode::Add,
            first: 2,
            last: 2,
            source: source.display().to_string(),
            component: "alpha".into(),
        });
        let frame = render(&p, 2.0, 8, 1.0)?;
        assert_eq!(frame.alpha[0], 0.0);
        assert!((frame.alpha[2] - 64.0 / 255.0).abs() < 1e-5);
        assert_eq!(render(&p, 1.0, 1, 0.0)?.alpha[2], 0.0);
        Ok(())
    }

    #[test]
    fn roundtrip_straight_rgba16_and_premultiplied_multichannel_exr() -> Result<()> {
        let p = project(vec![
            shape("a", "hair", Mode::Add, rect(0.5, 0.0, 4.0, 8.0)),
            shape("b", "hand", Mode::Add, rect(5.0, 0.0, 8.0, 8.0)),
        ]);
        let frame = render(&p, 1.0, 1, 0.0)?;
        let dir = tempfile::tempdir()?;
        let png = dir.path().join("hair.png");
        let exr = dir.path().join("all.exr");
        frame.png(&png, "hair")?;
        let image = image::open(png)?.into_rgba16();
        assert_eq!(image.get_pixel(0, 0).0, [65535, 65535, 65535, 32768]);
        assert_eq!(image.get_pixel(6, 0).0[3], 0);
        frame.exr(&exr)?;
        let channels = read_first_flat_layer_from_file(&exr)?
            .layer_data
            .channel_data
            .list;
        assert_eq!(channels.len(), 6);
        for c in channels {
            let expected = match c.name.to_string().as_str() {
                "hand.A" => &frame.channels["hand"],
                "hair.A" => &frame.channels["hair"],
                "R" | "G" | "B" | "A" => &frame.alpha,
                name => panic!("unexpected EXR channel {name}"),
            };
            assert!(c.sample_data.values_as_f32().eq(expected.iter().copied()));
        }
        let split = dir.path().join("hair.exr");
        frame.exr_channel(&split, "hair")?;
        let channels = read_first_flat_layer_from_file(split)?
            .layer_data
            .channel_data
            .list;
        assert_eq!(channels.len(), 4);
        for c in channels {
            assert!(
                c.sample_data
                    .values_as_f32()
                    .eq(frame.channels["hair"].iter().copied())
            );
        }
        Ok(())
    }
}
