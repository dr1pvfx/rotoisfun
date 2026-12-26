use super::{ReviewGif, View};
use anyhow::{Result, ensure};
use image::RgbImage;
use rayon::prelude::*;

pub(super) struct Source<'a> {
    pub stride: usize,
    pub plate: Option<&'a RgbImage>,
    pub a: &'a [f32],
    pub b: &'a [f32],
}

const BG: u8 = 252;
const INK: u8 = 253;
const LIME: u8 = 254;
const AMBER: u8 = 255;
const GRAY: u8 = 191;
const GAP: usize = 12;
const TOP: usize = 44;
const FOOT: usize = 42;

pub(super) struct Layout {
    pub size: [usize; 2],
    pub panel: [usize; 2],
    crop: [u32; 2],
    gain: u32,
    pitch: usize,
}

pub(super) fn palette() -> Vec<u8> {
    let mut colors = Vec::with_capacity(256 * 3);
    for i in 0..=GRAY {
        colors.extend([((i as u32 * 255 + 95) / GRAY as u32) as u8; 3]);
    }
    for i in 0..60 {
        let v = i as f32 / 59.;
        colors.extend([(v * 255.) as u8, (v * 164.) as u8, (v * 91.) as u8]);
    }
    colors.extend([17, 22, 28, 240, 244, 249, 191, 243, 123, 255, 181, 113]);
    colors
}

impl Layout {
    pub fn new(crop: [u32; 2], req: &ReviewGif) -> Result<Self> {
        let zoom = req
            .zoom
            .unwrap_or_else(|| (640. / crop[0].max(crop[1]) as f64).min(4.));
        ensure!(
            zoom > 0. && zoom <= 16.,
            "zoom must be positive and at most 16"
        );
        let panel = crop.map(|size| (size as f64 * zoom).round().max(1.) as usize);
        ensure!(
            panel[0].max(panel[1]) <= 1024,
            "panels must fit 1024 pixels per side. Decrease zoom or crop tighter"
        );
        let pitch = panel[0].max(150) + GAP;
        let count = 2 + usize::from(req.plate) + usize::from(req.gain > 0);
        let size = [GAP + count * pitch, TOP + panel[1] + FOOT];
        Ok(Self {
            size,
            panel,
            crop,
            gain: req.gain,
            pitch,
        })
    }

    pub fn draw(&self, view: View, index: usize, total: usize, src: Source<'_>) -> Vec<u8> {
        let [w, h] = self.size;
        let [pw, ph] = self.panel;
        let mut data = vec![BG; w * h];
        let first = usize::from(src.plate.is_some());
        let left = GAP + (self.pitch - GAP - pw) / 2;
        let xs = axis(view.origin[0], self.crop[0], pw);
        let ys = axis(view.origin[1], self.crop[1], ph);
        data[TOP * w..(TOP + ph) * w]
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, weights) in xs.iter().enumerate() {
                    let (mut luma, mut a, mut b, mut delta) = (0., 0., 0., 0.);
                    for &(v, wy) in &ys[y] {
                        for &(u, wx) in weights {
                            let j = v * src.stride + u;
                            let weight = wx * wy;
                            a += weight * src.a[j];
                            b += weight * src.b[j];
                            delta += weight * (src.a[j] - src.b[j]).abs();
                            if let Some(plate) = src.plate {
                                let [r, g, b] = plate.get_pixel(u as u32, v as u32).0;
                                luma += weight
                                    * (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32)
                                    / 255.;
                            }
                        }
                    }
                    let gray = |v: f32| (v.clamp(0., 1.) * GRAY as f32).round() as u8;
                    if first != 0 {
                        row[left + x] = gray(luma)
                    }
                    let col = left + x + first * self.pitch;
                    row[col] = gray(a);
                    row[col + self.pitch] = gray(b);
                    if self.gain > 0 {
                        row[col + 2 * self.pitch] =
                            GRAY + 1 + ((delta * self.gain as f32).min(1.) * 59.).round() as u8;
                    }
                }
            });
        let mut label = |n: usize, title: &str, color: u8| {
            let x = GAP + n * self.pitch;
            for y in 14..30 {
                data[y * w + x..y * w + x + 4].fill(color);
            }
            text(&mut data, w, x + 14, 15, title, color);
        };
        if first > 0 {
            label(0, "PLATE", INK);
        }
        label(first, "BEFORE", INK);
        label(first + 1, "AFTER", LIME);
        if self.gain > 0 {
            label(first + 2, &format!("CHANGE X{}", self.gain), AMBER);
        }
        let ink = if view.peak { AMBER } else { LIME };
        let frame = format!("FRAME {}", view.frame);
        let x = w - GAP - frame.len() * 12;
        text(&mut data, w, x, h - FOOT + 14, &frame, ink);
        let end = x - 20;
        let head = GAP + (end - GAP) * index / total.saturating_sub(1).max(1);
        for y in h - FOOT + 20..h - FOOT + 22 {
            data[y * w + GAP..y * w + head].fill(LIME);
            data[y * w + head..y * w + end].fill(48);
        }
        for y in h - FOOT + 13..h - FOOT + 29 {
            data[y * w + head..y * w + head + 3].fill(ink);
        }
        data
    }
}

// Area averaging on reductions and linear interpolation when enlarging.
// Clip taps to the crop so neighboring source pixels cannot leak in.
fn axis(origin: f64, size: u32, dst: usize) -> Vec<Vec<(usize, f32)>> {
    let step = size as f64 / dst as f64;
    let width = step.max(1.);
    (0..dst)
        .map(|i| {
            let start =
                origin + ((i as f64 + 0.5) * step - width * 0.5).clamp(0., size as f64 - width);
            let stop = (start + width).min(origin + size as f64);
            (start.floor() as usize..stop.ceil() as usize)
                .map(|j| {
                    let len = stop.min((j + 1) as f64) - start.max(j as f64);
                    (j, (len / width) as f32)
                })
                .collect()
        })
        .collect()
}

// Tiny fixed labels keep exports independent of system fonts.
fn text(data: &mut [u8], w: usize, left: usize, top: usize, label: &str, color: u8) {
    for (i, c) in label.bytes().enumerate() {
        let rows: [u8; 7] = match c {
            b'0' => [14, 17, 19, 21, 25, 17, 14],
            b'1' => [4, 12, 4, 4, 4, 4, 14],
            b'2' => [14, 17, 1, 2, 4, 8, 31],
            b'3' => [30, 1, 1, 14, 1, 1, 30],
            b'4' => [2, 6, 10, 18, 31, 2, 2],
            b'5' => [31, 16, 16, 30, 1, 1, 30],
            b'6' => [14, 16, 16, 30, 17, 17, 14],
            b'7' => [31, 1, 2, 4, 8, 8, 8],
            b'8' => [14, 17, 17, 14, 17, 17, 14],
            b'9' => [14, 17, 17, 15, 1, 1, 14],
            b'-' => [0, 0, 0, 31, 0, 0, 0],
            b'A' => [14, 17, 17, 31, 17, 17, 17],
            b'B' => [30, 17, 17, 30, 17, 17, 30],
            b'C' => [14, 17, 16, 16, 16, 17, 14],
            b'E' => [31, 16, 16, 30, 16, 16, 31],
            b'F' => [31, 16, 16, 30, 16, 16, 16],
            b'G' => [14, 17, 16, 23, 17, 17, 15],
            b'H' => [17, 17, 17, 31, 17, 17, 17],
            b'L' => [16, 16, 16, 16, 16, 16, 31],
            b'M' => [17, 27, 21, 21, 17, 17, 17],
            b'N' => [17, 25, 21, 19, 17, 17, 17],
            b'O' => [14, 17, 17, 17, 17, 17, 14],
            b'P' => [30, 17, 17, 30, 16, 16, 16],
            b'R' => [30, 17, 17, 30, 20, 18, 17],
            b'T' => [31, 4, 4, 4, 4, 4, 4],
            b'X' => [17, 17, 10, 4, 10, 17, 17],
            _ => [0; 7],
        };
        for (r, mask) in rows.iter().enumerate() {
            for dx in 0..5 {
                if mask & (16 >> dx) != 0 {
                    let k = (top + 2 * r) * w + left + 12 * i + 2 * dx;
                    data[k..k + 2].fill(color);
                    data[k + w..k + w + 2].fill(color);
                }
            }
        }
    }
}
