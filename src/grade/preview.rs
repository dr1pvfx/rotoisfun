//! Contact sheets read the actual master from disk. Never display source RGBA.
use crate::{lettering::text, store};
use anyhow::{Context, Result, ensure};
use clap::Args;
use exr::prelude::{MetaData, Vec2, read_first_flat_layer_from_file};
use image::{
    GrayImage, ImageFormat, Luma, Rgb, RgbImage,
    imageops::{self, FilterType},
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{io::Cursor, path::PathBuf};

#[derive(Args, Deserialize, JsonSchema, Debug)]
#[serde(deny_unknown_fields)]
pub struct Preview {
    /// One actual multichannel master EXR.
    #[arg(long)]
    exr: PathBuf,
    /// Matte names without .A, or Z and depth_raw.Z for camera depth. Defaults to named mattes.
    #[arg(long = "channel")]
    #[serde(default)]
    channels: Vec<String>,
    /// Fixed white and black distances for log depth previews, in meters.
    #[arg(long, num_args = 2)]
    #[serde(default)]
    depth_range: Vec<f32>,
    /// Display-relative left, top, width, height.
    #[arg(long, num_args = 4)]
    #[serde(default)]
    crop: Vec<u32>,
}

fn label(canvas: &mut RgbImage, x: u32, y: u32, w: u32, number: usize, name: &str) {
    let mut mask = vec![0; w as usize * 14];
    let mut title = name.to_ascii_uppercase().replace('_', " ");
    let cap = (w as usize - 52) / 12;
    if title.len() > cap {
        title.truncate(cap - 2);
        title.push_str("..");
    }
    text(&mut mask, w as usize, 0, 0, &format!("{number:02}"), 1);
    text(&mut mask, w as usize, 40, 0, &title, 2);
    for (i, c) in mask.into_iter().enumerate() {
        if c != 0 {
            canvas.put_pixel(
                x + i as u32 % w,
                y + i as u32 / w,
                Rgb(if c == 1 {
                    [178, 237, 126]
                } else {
                    [231, 236, 243]
                }),
            );
        }
    }
}

impl Preview {
    pub fn image(self) -> Result<(Value, Vec<u8>)> {
        let path = store::resolve(&self.exr)?;
        ensure!(
            path.is_file()
                && path
                    .extension()
                    .is_some_and(|s| s.eq_ignore_ascii_case("exr")),
            "use a master EXR"
        );
        let meta = MetaData::read_from_file(&path, false)?;
        ensure!(meta.headers.len() == 1, "use a flat single-part master");
        let header = &meta.headers[0];
        let Vec2(w, h) = header.layer_size;
        ensure!(
            !header.deep
                && w <= 32768
                && h <= 32768
                && w * h <= 134_217_728
                && header.channels.list.len() <= 70
                && w * h * header.channels.list.len() <= 512_000_000,
            "EXR exceeds preview limits"
        );
        let file = read_first_flat_layer_from_file(&path)?;
        let win = file.attributes.display_window;
        let layer = file.layer_data;
        let Vec2(dw, dh) = win.size;
        let Vec2(ox, oy) = layer.attributes.layer_position;
        let dx = i64::from(win.position.x()) - i64::from(ox);
        let dy = i64::from(win.position.y()) - i64::from(oy);
        ensure!(
            layer.size == Vec2(w, h)
                && dx >= 0
                && dy >= 0
                && dw > 0
                && dh > 0
                && dw <= w
                && dh <= h
                && dx as usize + dw <= w
                && dy as usize + dh <= h,
            "expected data covering display"
        );
        let [left, top, cw, ch] = if self.crop.is_empty() {
            [0, 0, dw as u32, dh as u32]
        } else {
            self.crop
                .try_into()
                .ok()
                .context("crop needs x y width height")?
        };
        ensure!(
            cw > 0
                && ch > 0
                && cw <= dw as u32
                && ch <= dh as u32
                && left <= dw as u32 - cw
                && top <= dh as u32 - ch,
            "crop outside display"
        );
        let [near, far] = if self.depth_range.is_empty() {
            [0.25, 100.]
        } else {
            self.depth_range
                .try_into()
                .ok()
                .context("depth_range needs near and far in meters")?
        };
        ensure!(
            near > 0. && near < far && far.is_finite(),
            "expected 0 < near < far"
        );
        let mut names = self.channels;
        let list = &layer.channel_data.list;
        if names.is_empty() {
            names = list
                .iter()
                .filter_map(|c| c.name.to_string().strip_suffix(".A").map(str::to_owned))
                .collect();
        }
        ensure!(
            (1..=20).contains(&names.len()),
            "select 1 to 20 mattes or depth planes"
        );
        let n = names.len() as u32;
        let cols = match n {
            1 => 1,
            2 | 4 => 2,
            3 | 5..=9 => 3,
            _ => 4,
        };
        let rows = n.div_ceil(cols);
        let tw = (1536 - 16 * (cols + 1)) / cols;
        let th = (1440 - 16 - rows * 48) / rows;
        let scale = (tw as f64 / cw as f64).min(th as f64 / ch as f64).min(3.);
        let pw = (cw as f64 * scale).round().max(1.) as u32;
        let ph = (ch as f64 * scale).round().max(1.) as u32;
        let tile = pw.max(224);
        let mut out = RgbImage::from_pixel(
            16 + cols * (tile + 16),
            16 + rows * (ph + 48),
            Rgb([16, 21, 28]),
        );
        let mut samples = vec![];
        for (i, name) in names.iter().enumerate() {
            ensure!(
                name.is_ascii() && !name.is_empty() && !names[..i].contains(name),
                "use distinct ASCII matte names"
            );
            let depth = matches!(name.as_str(), "Z" | "depth_raw.Z")
                && list.iter().any(|c| c.name.to_string() == *name);
            let key = if depth {
                name.clone()
            } else {
                format!("{name}.A")
            };
            let channel = list
                .iter()
                .find(|c| c.name.to_string() == key)
                .with_context(|| format!("missing {key}"))?;
            ensure!(
                channel.sampling == Vec2(1, 1) && channel.sample_data.len() == w * h,
                "unexpected subsampling"
            );
            let mut plane = GrayImage::new(cw, ch);
            let mut sum = 0.;
            let mut peak = 0f32;
            let mut low = f32::INFINITY;
            let mut valid = 0u64;
            for (x, y, p) in plane.enumerate_pixels_mut() {
                let index =
                    ((y + top) as usize + dy as usize) * w + (x + left) as usize + dx as usize;
                let v = channel.sample_data.value_by_flat_index(index).to_f32();
                let value = if depth {
                    ensure!(v.is_finite() && v >= 0., "invalid metric value in {key}");
                    if v == 0. {
                        continue;
                    }
                    ((far.ln() - v.ln()) / (far.ln() - near.ln())).clamp(0., 1.)
                } else {
                    ensure!((0.0..=1.0).contains(&v), "invalid coverage in {key}");
                    v
                };
                valid += 1;
                low = low.min(v);
                sum += v as f64;
                peak = peak.max(v);
                *p = Luma([(value * 255.).round() as u8]);
            }
            if depth {
                samples.push(json!({"channel":key, "units":"meters", "valid":valid,
                    "min":(valid>0).then_some(low),"max":(valid>0).then_some(peak),
                    "mean":(valid>0).then(|| sum/valid as f64),
                    "log_white_black_m":[near,far]}));
            } else {
                samples.push(json!({"channel":key,"mean":sum/(cw*ch) as f64,"max":peak}));
            }
            let reduced = imageops::resize(&plane, pw, ph, FilterType::Triangle);
            let x0 = 16 + i as u32 % cols * (tile + 16);
            let y0 = 16 + i as u32 / cols * (ph + 48);
            label(&mut out, x0, y0, tile, i + 1, name);
            for (x, y, p) in reduced.enumerate_pixels() {
                out.put_pixel(x0 + (tile - pw) / 2 + x, y0 + 28 + y, Rgb([p.0[0]; 3]));
            }
        }
        let mut png = Cursor::new(Vec::new());
        out.write_to(&mut png, ImageFormat::Png)?;
        Ok((
            json!({"exr":self.exr,"crop":[left,top,cw,ch],"columns":cols,"samples":samples}),
            png.into_inner(),
        ))
    }
}
