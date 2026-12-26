//! CPU scan conversion. Each Rayon job owns a row of one matte. Reuse row scratch
//! across splines, so a long shape stack never allocates a plane per spline.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use exr::prelude::{
    AnyChannel, AnyChannels, Encoding, FlatSamples, Image, ReadChannels, ReadLayers, Vec2,
    WritableImage, f16, read,
};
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

#[derive(Copy, Clone)]
pub struct ExrLayout {
    pub origin: [i32; 2],
    pub pixel_aspect: f32,
}
impl Default for ExrLayout {
    fn default() -> Self {
        Self {
            origin: [0, 0],
            pixel_aspect: 1.,
        }
    }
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

    /// A coverage-only, full-resolution grayscale split for a matte reader.
    pub fn gray_png(&self, path: &Path, channel: &str) -> Result<()> {
        gray_png(path, self.width, self.height, self.plane(channel)?)
    }
    pub fn exr_channel(&self, path: &Path, channel: &str) -> Result<()> {
        self.export_exr(path, Some(channel), false, false, Default::default())
    }

    /// One flat part. Premultiplied white and all named alpha planes are
    /// coverage data, independent of the plate's color space and view.
    pub fn export_exr(
        &self,
        path: &Path,
        channel: Option<&str>,
        full_float: bool,
        verify: bool,
        layout: ExrLayout,
    ) -> Result<()> {
        let alpha = self.plane(channel.unwrap_or("alpha"))?;
        let samples = |values: &[f32]| {
            if full_float {
                FlatSamples::F32(values.to_vec())
            } else {
                FlatSamples::F16(values.par_iter().map(|&v| f16::from_f32(v)).collect())
            }
        };
        let matte = samples(alpha);
        let mut channels = exr::prelude::SmallVec::new();
        for name in ["R", "G", "B"] {
            channels.push(AnyChannel::new(name, matte.clone()));
        }
        channels.push(AnyChannel::new("A", matte));
        if channel.is_none() {
            for (name, plane) in &self.channels {
                channels.push(AnyChannel::new(
                    format!("{name}.A").as_str(),
                    samples(plane),
                ));
            }
        }
        let mut image = Image::from_encoded_channels(
            (self.width as usize, self.height as usize),
            Encoding::SMALL_LOSSLESS,
            AnyChannels::sort(channels),
        );
        let position = Vec2(layout.origin[0], layout.origin[1]);
        image.attributes.display_window.position = position;
        image.attributes.pixel_aspect = layout.pixel_aspect;
        image.layer_data.attributes.layer_position = position;
        image.write().to_file(path)?;
        if verify {
            self.verify_exr(path, channel, full_float, layout)
                .with_context(|| format!("verifying {}", path.display()))?;
        }
        Ok(())
    }

    fn verify_exr(
        &self,
        path: &Path,
        channel: Option<&str>,
        full_float: bool,
        layout: ExrLayout,
    ) -> Result<()> {
        let image = read()
            .no_deep_data()
            .largest_resolution_level()
            .all_channels()
            .all_layers()
            .all_attributes()
            .pedantic()
            .from_file(path)?;
        ensure!(image.layer_data.len() == 1, "expected one flat EXR part");
        let layer = &image.layer_data[0];
        let size = Vec2(self.width as usize, self.height as usize);
        let window = image.attributes.display_window;
        ensure!(
            window.position == Vec2(layout.origin[0], layout.origin[1])
                && image.attributes.pixel_aspect == layout.pixel_aspect
                && window.size == size
                && layer.attributes.layer_position == window.position
                && layer.size == size,
            "EXR display or data window differs from render"
        );
        let rgba = self.plane(channel.unwrap_or("alpha"))?;
        let mut expected = BTreeMap::new();
        for name in ["R", "G", "B", "A"] {
            expected.insert(name.to_owned(), rgba);
        }
        if channel.is_none() {
            for (name, plane) in &self.channels {
                expected.insert(format!("{name}.A"), plane.as_slice());
            }
        }
        for saved in &layer.channel_data.list {
            let name = saved.name.to_string();
            let plane = expected
                .remove(&name)
                .with_context(|| format!("unexpected EXR channel {name}"))?;
            ensure!(
                saved.sampling == Vec2(1, 1) && saved.sample_data.len() == plane.len(),
                "wrong EXR sampling for {name}"
            );
            let mismatch = match &saved.sample_data {
                FlatSamples::F32(data) if full_float => data
                    .par_iter()
                    .zip(plane)
                    .position_first(|(&v, &a)| !v.is_finite() || v.to_bits() != a.to_bits()),
                FlatSamples::F16(data) if !full_float => {
                    data.par_iter().zip(plane).position_first(|(&v, &a)| {
                        !v.is_finite() || v.to_bits() != f16::from_f32(a).to_bits()
                    })
                }
                _ => anyhow::bail!("wrong EXR sample type for {name}"),
            };
            if let Some(i) = mismatch {
                anyhow::bail!(
                    "saved EXR channel {name} differs from render at ({}, {})",
                    i % size.0,
                    i / size.0
                );
            }
        }
        ensure!(
            expected.is_empty(),
            "missing EXR channels {:?}",
            expected.keys()
        );
        Ok(())
    }
}

pub(crate) fn gray_png(path: &Path, width: u32, height: u32, plane: &[f32]) -> Result<()> {
    let data: Vec<u16> = plane
        .par_iter()
        .map(|a| (a * 65535. + 0.5) as u16)
        .collect();
    let image = image::ImageBuffer::<image::Luma<u16>, _>::from_raw(width, height, data)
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
        let edges = outline(&key);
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

/// Closed cubic outline shared by rasterization and tracking masks.
pub(crate) fn outline(key: &Key) -> Vec<[V; 2]> {
    let mut edges = Vec::new();
    let points = &key.points;
    for (a, b) in points.iter().zip(points.iter().cycle().skip(1)) {
        let c = [a.p[0] + a.o[0], a.p[1] + a.o[1]];
        let d = [b.p[0] + b.i[0], b.p[1] + b.i[1]];
        flatten(&mut edges, [a.p, c, d, b.p], 0);
    }
    edges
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

struct Row {
    stack: Vec<f32>,
    mask: Vec<f32>,
    distance2: Vec<f32>,
    edges: Vec<[V; 2]>,
    cuts: Vec<f32>,
    crossings: Vec<[f64; 2]>,
}

impl Row {
    fn new(width: usize) -> Self {
        Self {
            stack: vec![0.0; width],
            mask: vec![0.0; width],
            distance2: vec![0.0; width],
            edges: Vec::new(),
            cuts: Vec::new(),
            crossings: Vec::new(),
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
        self.edges.clear();
        self.cuts.clear();
        self.cuts.extend([y, y + 1.0]);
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
            self.edges.push([lo, hi]);
            for h in [lo[1], hi[1]] {
                if y < h && h < y + 1.0 {
                    self.cuts.push(h);
                }
            }
        }
        coverage(
            mask,
            &self.edges,
            &mut self.crossings,
            &mut self.cuts,
            x.start as f64,
        );
        if path.radius > 0.0 {
            let at_edge = feather(0.5, path.radius);
            for (coverage, &d2) in mask.iter_mut().zip(&self.distance2[x.clone()]) {
                if d2 < halo * halo || (*coverage > 0.0 && *coverage < 1.0) {
                    // Across a diagonal, a partly covered pixel center may
                    // already be over half a pixel from the nearest edge.
                    // Extend the profile continuously into the halo, with
                    // opposite offsets for the inside and outside edges.
                    let offset = *coverage - 0.5;
                    *coverage = feather(offset, path.radius);
                    if d2 > 0.25 {
                        *coverage += 2.0 * offset * (feather(d2.sqrt(), path.radius) - at_edge);
                    }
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

fn coverage(
    mask: &mut [f32],
    edges: &[[V; 2]],
    crossings: &mut Vec<[f64; 2]>,
    cuts: &mut Vec<f32>,
    origin: f64,
) {
    if edges.is_empty() {
        return;
    }
    // Between consecutive vertices each inside run is a trapezoid.
    // Integrate its area to avoid vertical sample grid quantization.
    cuts.sort_unstable_by(f32::total_cmp);
    cuts.dedup();
    let dense = cuts.len() > 32;
    if dense {
        cuts[1] = cuts[0] + 1.0;
        cuts.truncate(2);
    }
    for cut in cuts.windows(2) {
        let top = cut[0] as f64;
        let bottom = cut[1] as f64;
        let height = bottom - top;
        // Bound work for unusually dense geometry and preserve even/odd
        // fill when two edges swap order inside this strip.
        if dense || !strip(mask, edges, crossings, origin, [top, bottom], height) {
            for i in 0..16 {
                let mid = top + (i as f64 + 0.5) * height / 16.0;
                strip(mask, edges, crossings, origin, [mid, mid], height / 16.0);
            }
        }
    }
}

fn strip(
    mask: &mut [f32],
    edges: &[[V; 2]],
    crossings: &mut Vec<[f64; 2]>,
    origin: f64,
    [a, b]: [f64; 2],
    weight: f64,
) -> bool {
    crossings.clear();
    for &[lo, hi] in edges {
        if a < lo[1] as f64 || a >= hi[1] as f64 {
            continue;
        }
        let t = |v: f64| (v - lo[1] as f64) / (hi[1] as f64 - lo[1] as f64);
        let at = |v| lo[0] as f64 - origin + t(v) * (hi[0] as f64 - lo[0] as f64);
        crossings.push([at(a), at(b)]);
    }
    crossings.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    if crossings.windows(2).any(|p| p[0][1] > p[1][1]) {
        return false;
    }
    for pair in crossings.chunks_exact(2) {
        trapezoid(mask, pair[0], pair[1], weight);
    }
    true
}

// Average of clamp(x(y) - column, 0, 1) along one linear edge. Integrate the
// ramp and the saturated interval separately to avoid cancellation off plate.
fn left_area([a, b]: [f64; 2], column: f64) -> f64 {
    let lo = a.min(b) - column;
    let hi = a.max(b) - column;
    if hi <= 0.0 {
        0.0
    } else if lo >= 1.0 {
        1.0
    } else if lo >= 0.0 && hi <= 1.0 {
        (lo + hi) * 0.5
    } else {
        let a = lo.max(0.0);
        let b = hi.min(1.0);
        ((b - a) * (b + a) * 0.5 + (hi - 1.0).max(0.0)) / (hi - lo)
    }
}

fn trapezoid(row: &mut [f32], left: [f64; 2], right: [f64; 2], weight: f64) {
    let start = (left[0].min(left[1]) as usize).min(row.len());
    let end = (right[0].max(right[1]).ceil() as usize).min(row.len());
    let i = (left[0].max(left[1]).ceil() as usize).min(end);
    let j = (right[0].min(right[1]) as usize).clamp(i, end);
    for v in &mut row[i..j] {
        *v += weight as f32;
    }
    for x in (start..i).chain(j..end) {
        let area = left_area(right, x as f64) - left_area(left, x as f64);
        row[x] += (area * weight) as f32;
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
    fn constant_vertical_speed_yields_linear_alpha_and_preserves_thin_detail() -> Result<()> {
        let mut s = shape("body", "main", Mode::Add, rect(1.0, 2.0, 10.0, 5.0));
        s.keys.insert(3, rect(1.0, 3.0, 10.0, 6.0));
        let fine = shape("wire", "wire", Mode::Add, rect(2.0, 0.0, 8.0, 1.0 / 32.0));
        let p = project(vec![s, fine]);
        for i in 0..=64 {
            let frame = render(&p, 1.0 + i as f64 / 32.0, 1, 0.0)?;
            let alpha = frame.plane("main")?;
            assert_eq!(alpha[2 * 16 + 5], 1.0 - i as f32 / 64.0);
            assert_eq!(alpha[5 * 16 + 5], i as f32 / 64.0);
            assert_eq!(alpha.iter().sum::<f32>(), 27.0);
            assert_eq!(frame.plane("wire")?[4], 1.0 / 32.0);
        }
        Ok(())
    }

    #[test]
    fn sloped_feather_is_continuous_through_partial_coverage() {
        let mut row = Row::new(16);
        let mut prev = 1.0;
        for i in 0..=192 {
            let y = 1.875 + i as f32 / 64.0;
            let mut k = rect(0.0, y, 16.0, 9.0);
            k.points[1].p[1] += 4.0;
            k.feather = 1.5;
            row.stack.fill(0.0);
            row.apply(&Contour::new(&Mode::Add, k, 16), 5.0);
            let a = row.stack[8];
            assert!((0.0..=0.016).contains(&(prev - a)), "{i}: {prev} to {a}");
            prev = a;
        }
        assert_eq!(prev, 0.0);
    }

    #[test]
    fn shallow_edges_preserve_area_and_crossing_edges_use_even_odd_fill() {
        let mut row = Row::new(16);
        let mut triangle = rect(1.0, 0.25, 13.0, 0.75);
        triangle.points.pop();
        row.apply(&Contour::new(&Mode::Add, triangle, 16), 0.0);
        assert!((row.stack.iter().sum::<f32>() - 3.0).abs() < 1e-5);
        assert!((row.stack[1] - 1.0 / 48.0).abs() < 1e-6);
        row.stack.fill(0.0);
        let mut crossed = rect(0.0, 0.0, 8.0, 1.0);
        crossed.points.swap(2, 3);
        row.apply(&Contour::new(&Mode::Add, crossed, 16), 0.0);
        assert_eq!(row.stack.iter().sum::<f32>(), 4.0);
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
    fn exr_verification_catches_bad_splits_hidden_by_union() -> Result<()> {
        let project = project(vec![
            shape("opaque", "body", Mode::Add, rect(0.0, 0.0, 16.0, 8.0)),
            shape("strand", "hair", Mode::Add, rect(0.33333, 0.0, 5.0, 8.0)),
        ]);
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("frame.exr");
        for full_float in [false, true] {
            let mut frame = render(&project, 1.0, 1, 0.0)?;
            frame.export_exr(&path, None, full_float, true, Default::default())?;
            assert!(
                frame
                    .verify_exr(&path, None, !full_float, Default::default())
                    .is_err()
            );
            assert!(
                frame
                    .verify_exr(&path, Some("body"), full_float, Default::default())
                    .is_err()
            );
            assert_eq!(frame.alpha[31], 1.0);
            frame.channels.get_mut("hair").unwrap()[31] = 0.75;
            let error = frame
                .verify_exr(&path, None, full_float, Default::default())
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("hair.A differs from render at (15, 1)")
            );
            frame.height += 1;
            let error = frame
                .verify_exr(&path, None, full_float, Default::default())
                .unwrap_err();
            assert!(error.to_string().contains("window differs"));
        }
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
        frame.export_exr(&exr, None, false, true, Default::default())?;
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
