//! Local before / after loops. Keep plate frames opt-in, burn labels outside
//! the crop and preserve the original frame numbers in each review window.
use crate::{api::Run, matte_check, media, model::Project, render, store};
use anyhow::{Context, Result, ensure};
use clap::Args;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    io::{BufWriter, Write},
    path::PathBuf,
};

mod display;

#[derive(Clone, Copy, Debug, Deserialize, JsonSchema)]
struct Focus(i32, f64, f64);

impl std::str::FromStr for Focus {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        let [f, x, y]: [&str; 3] = s
            .split(',')
            .map(str::trim)
            .collect::<Vec<_>>()
            .try_into()
            .ok()
            .context("expected FRAME,X,Y")?;
        Ok(Self(f.parse()?, x.parse()?, y.parse()?))
    }
}

fn alpha() -> String {
    "alpha".into()
}
fn one() -> u32 {
    1
}
fn half() -> f64 {
    0.5
}
fn radius() -> u32 {
    5
}

#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReviewGif {
    /// After project.
    project: PathBuf,
    /// New local .gif path.
    #[arg(long)]
    output: PathBuf,
    /// Before project. Omit to compare two channels in one project.
    #[arg(long)]
    reference: Option<PathBuf>,
    /// Before channel, defaults to channel in reference.
    #[arg(long)]
    compare: Option<String>,
    /// After channel.
    #[arg(long, default_value = "alpha")]
    #[serde(default = "alpha")]
    channel: String,
    #[arg(long)]
    first: Option<i32>,
    #[arg(long)]
    last: Option<i32>,
    /// Include the project's source footage as grayscale. Off by default.
    #[arg(long)]
    #[serde(default)]
    plate: bool,
    /// Show amplified absolute alpha changes in amber. Zero hides them.
    #[arg(long, default_value_t = 0)]
    #[serde(default)]
    gain: u32,
    /// Static [left, top, width, height] in plate pixels. Defaults to full image.
    #[arg(long, num_args = 4)]
    #[serde(default)]
    crop: Vec<u32>,
    /// Moving crop centers [frame,x,y] in order. Interpolate between keys.
    #[arg(long, value_name = "FRAME,X,Y")]
    #[serde(default)]
    track: Vec<Focus>,
    /// Independent [frame,x,y] review windows around QC peaks.
    #[arg(long, value_name = "FRAME,X,Y")]
    #[serde(default)]
    points: Vec<Focus>,
    /// [width,height] in source pixels for track or points. Default up to 192 square.
    #[arg(long, num_args = 2)]
    #[serde(default)]
    window: Vec<u32>,
    /// Frames on each side of a review point.
    #[arg(long, default_value_t = 5)]
    #[serde(default = "radius")]
    radius: u32,
    /// Output pixels per source pixel. Default fits a 640-pixel panel.
    #[arg(long)]
    zoom: Option<f64>,
    /// Playback speed in frames per second. Defaults to project FPS, capped at 50.
    #[arg(long)]
    fps: Option<f64>,
    #[arg(long, default_value_t = 1)]
    #[serde(default = "one")]
    samples: u32,
    #[arg(long, default_value_t = 0.5)]
    #[serde(default = "half")]
    shutter: f64,
}

const MAX_FRAMES: usize = 1000;

#[derive(Clone, Copy)]
struct View {
    frame: i32,
    origin: [f64; 2],
    peak: bool,
}

impl ReviewGif {
    /// Build the complete schedule before allocating the first frame. Preserve
    /// separate visits to the same frame at different review positions.
    fn views(&self, p: &Project) -> Result<([u32; 2], Vec<View>)> {
        let (first, last) = (self.first.unwrap_or(p.first), self.last.unwrap_or(p.last));
        p.range(first, last)?;
        let moving = !self.track.is_empty() || !self.points.is_empty();
        ensure!(
            self.track.is_empty() || self.points.is_empty(),
            "use one of track or points"
        );
        ensure!(
            self.track.len() <= MAX_FRAMES
                && self.points.len() <= MAX_FRAMES
                && self.radius <= MAX_FRAMES as u32,
            "too many keys, points or neighboring frames"
        );
        ensure!(
            !moving || self.crop.is_empty(),
            "use window with track or points"
        );
        ensure!(
            moving || self.window.is_empty(),
            "window needs track or points"
        );
        let (w, h) = (p.width, p.height);
        let [left, top, cw, ch] = if moving {
            match self.window.as_slice() {
                [] => [0, 0, w.min(192), h.min(192)],
                &[a, b] => [0, 0, a, b],
                _ => anyhow::bail!("window needs width, height"),
            }
        } else if self.crop.is_empty() {
            [0, 0, w, h]
        } else {
            self.crop
                .as_slice()
                .try_into()
                .context("crop needs left, top, width, height")?
        };
        ensure!(
            (1..=w).contains(&cw) && (1..=h).contains(&ch) && left <= w - cw && top <= h - ch,
            "crop is outside the plate"
        );
        for &Focus(frame, x, y) in self.track.iter().chain(&self.points) {
            p.range(frame, frame)?;
            ensure!(
                (0.0..w as f64).contains(&x) && (0.0..h as f64).contains(&y),
                "focus outside plate at frame {frame}"
            );
        }
        let center = |x: f64, y: f64| {
            [
                (x - cw as f64 * 0.5).clamp(0., (w - cw) as f64),
                (y - ch as f64 * 0.5).clamp(0., (h - ch) as f64),
            ]
        };
        let mut views = Vec::new();
        if self.points.is_empty() {
            ensure!(
                (last - first) < MAX_FRAMES as i32,
                "split the review into ranges of at most {MAX_FRAMES} frames"
            );
            ensure!(
                self.track.windows(2).all(|pair| pair[0].0 < pair[1].0),
                "track frame numbers must increase"
            );
            for frame in first..=last {
                let origin = if self.track.is_empty() {
                    [left as f64, top as f64]
                } else {
                    let i = self.track.partition_point(|k| k.0 < frame);
                    let Focus(a, x, y) = self.track[i.saturating_sub(1)];
                    let Focus(b, u, v) = self.track[i.min(self.track.len() - 1)];
                    let t = (frame - a) as f64 / (b - a).max(1) as f64;
                    center(x + (u - x) * t, y + (v - y) * t)
                };
                views.push(View {
                    frame,
                    origin,
                    peak: false,
                });
            }
        } else {
            for &Focus(f, x, y) in &self.points {
                ensure!(
                    (first..=last).contains(&f),
                    "review point outside requested range"
                );
                let r = self.radius as i32;
                for frame in first.max(f - r)..=last.min(f + r) {
                    ensure!(
                        views.len() < MAX_FRAMES,
                        "split review points into at most {MAX_FRAMES} output frames"
                    );
                    views.push(View {
                        frame,
                        origin: center(x, y),
                        peak: f == frame,
                    });
                }
            }
        }
        Ok(([cw, ch], views))
    }
}

fn subset(p: &mut Project, channels: &[&str]) {
    if !channels.contains(&"alpha") {
        p.shapes.retain(|s| channels.contains(&s.channel.as_str()));
        p.rasters.retain(|r| channels.contains(&r.channel.as_str()));
    }
}

impl Run for ReviewGif {
    fn run(self) -> Result<Value> {
        let mut p = store::load(&self.project)?;
        let (crop, views) = self.views(&p)?;
        let fps = self.fps.unwrap_or(p.fps.min(50.));
        ensure!(
            (0.1..=50.).contains(&fps),
            "GIF fps must be between 0.1 and 50"
        );
        ensure!(self.gain <= 100, "gain must be 0 to 100");
        ensure!(
            !self.plate || p.source.is_some(),
            "plate panel needs linked footage"
        );
        ensure!(
            self.reference.is_some() || self.compare.is_some(),
            "provide a reference project or compare channel"
        );
        let compare = self.compare.as_deref().unwrap_or(&self.channel);
        let mut reference = self.reference.as_deref().map(store::load).transpose()?;
        if let Some(other) = &mut reference {
            let first = views.iter().map(|v| v.frame).min().unwrap();
            let last = views.iter().map(|v| v.frame).max().unwrap();
            matte_check::compatible(&p, other, first, last)?;
            ensure!(
                (p.fps - other.fps).abs() < 0.001,
                "reference frame rate differs"
            );
            subset(other, &[compare]);
            subset(&mut p, &[&self.channel]);
        } else {
            ensure!(compare != self.channel, "choose two distinct channels");
            subset(&mut p, &[&self.channel, compare]);
        }
        let display = display::Layout::new(crop, &self)?;
        let [width, height] = display.size;
        ensure!(
            views.len() <= 320_000_000 / (width * height),
            "GIF exceeds 320 million display pixels. Reduce zoom or shorten the review"
        );
        let output = store::resolve(&self.output)?;
        ensure!(
            output.extension().is_some_and(|s| s == "gif"),
            "review output must end in .gif"
        );
        ensure!(
            !output.try_exists()? && !output.is_symlink(),
            "review destination already exists"
        );
        let dir = output.parent().context("missing output directory")?;
        std::fs::create_dir_all(dir)?;
        let mut temp = tempfile::NamedTempFile::new_in(dir)?;
        let (w, h) = (width as u16, height as u16);
        let mut gif = gif::Encoder::new(
            BufWriter::new(temp.as_file_mut()),
            w,
            h,
            &display::palette(),
        )?;
        gif.set_repeat(gif::Repeat::Infinite)?;
        let ticks = |n: usize| (n as f64 * 100. / fps).round() as u32;
        for (i, &view) in views.iter().enumerate() {
            let draw = |project: &Project| {
                render::render(project, view.frame as f64, self.samples, self.shutter)
            };
            let current = draw(&p)?;
            let previous = reference.as_ref().map(draw).transpose()?;
            let a = previous.as_ref().unwrap_or(&current).plane(compare)?;
            let b = current.plane(&self.channel)?;
            let plate = self
                .plate
                .then(|| media::plate(&p, view.frame))
                .transpose()?;
            let pixels = display.draw(
                view,
                i,
                views.len(),
                display::Source {
                    stride: p.width as usize,
                    plate: plate.as_ref(),
                    a,
                    b,
                },
            );
            gif.write_frame(&gif::Frame {
                width: w,
                height: h,
                buffer: pixels.into(),
                delay: (ticks(i + 1) - ticks(i)) as u16,
                ..Default::default()
            })?;
        }
        gif.into_inner()?.flush()?;
        temp.as_file().sync_all()?;
        let bytes = temp.as_file().metadata()?.len();
        temp.persist_noclobber(&output)?;
        Ok(
            json!({"output":output,"bytes":bytes,"frames":views.len(),"size":display.size,
            "window":crop,"panel_size":display.panel,"fps":fps,"duration_ms":ticks(views.len())*10,
            "plate":self.plate,"gain":self.gain, "channel":self.channel,"compare":compare,
            "revision":p.revision,"reference_revision":reference.map(|r|r.revision),
            "peaks":views.iter().filter(|v|v.peak).map(|v|v.frame).collect::<Vec<_>>()}),
        )
    }
}

#[cfg(test)]
mod tests;
