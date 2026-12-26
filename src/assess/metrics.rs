//! Sparse plate cues for review. Keep native-pixel neighbours for detail
//! checks so thin edges survive even when the shot is UHD.
use image::RgbImage;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub(super) struct Metrics {
    pub(super) green: f32,
    pub(super) blue: f32,
    pub(super) backing: Option<String>,
    pub(super) low_contrast: bool,
    pub(super) fine_detail: bool,
    pub(super) soft_edges: bool,
    pub(super) change: f32,
    pub(super) cut_candidate: bool,
}

pub(super) struct Sample {
    frame: Vec<[u8; 3]>,
    region: Vec<[u8; 3]>,
    histogram: [u32; 512],
}

// One deterministic sample per cell. Vary the offset to avoid locking
// onto a repeating texture, but keep identical locations across frames.
fn grid([x, y, w, h]: [u32; 4]) -> impl Iterator<Item = (u32, u32)> {
    let (nx, ny) = (w.min(192), h.min(128));
    let pos = |i, size, n, seed: u32| {
        let start = i * size / n;
        start + (((i + 1) * size / n - start) * (seed & 255) / 256)
    };
    (0..ny).flat_map(move |j| {
        (0..nx).map(move |i| {
            (
                x + pos(i, w, nx, i * 131 + j * 73),
                y + pos(j, h, ny, i * 43 + j * 157),
            )
        })
    })
}

#[derive(Default)]
struct Spread {
    count: u32,
    sum: [u32; 3],
    squares: [u32; 3],
}

impl Spread {
    fn add(&mut self, rgb: [u8; 3]) {
        self.count += 1;
        for (i, c) in rgb.into_iter().enumerate() {
            let v = u32::from(c);
            self.sum[i] += v;
            self.squares[i] += v * v;
        }
    }

    fn flat(&self, sigma: f64) -> bool {
        let n = f64::from(self.count);
        (0..3).all(|i| {
            f64::from(self.squares[i]) / n - (f64::from(self.sum[i]) / n).powi(2) < sigma * sigma
        })
    }
}

#[derive(Default)]
struct Color {
    count: u32,
    border: Spread,
    sides: [u32; 4],
}

impl Color {
    // A swatch, a blue sky above a horizon or a textured green hedge
    // should not by itself cause a recommendation to key the shot.
    fn backing(&self, total: u32, perimeter: u32, sides: [u32; 4]) -> bool {
        self.count * 5 >= total
            && self.border.count * 5 >= perimeter * 3
            && (0..4).all(|i| self.sides[i] * 10 >= sides[i])
            && (0..4).filter(|&i| self.sides[i] * 2 >= sides[i]).count() >= 3
            && self.border.flat(12.)
    }
}

fn difference(a: &[[u8; 3]], b: &[[u8; 3]]) -> f32 {
    let sum: u32 = a
        .iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(&x, &y)| u32::from(x.abs_diff(y)))
        .sum();
    sum as f32 / (765. * a.len() as f32)
}

// A narrow dark or light feature has contrasting pixels on BOTH sides.
// Compare the two-pixel slope to the six-pixel span for broad transitions.
// Weight by the inner contrast so weak fringes around a sharp step don't
// outvote the sharp edge itself.
fn edge([a, b, c, d, e]: [[u8; 3]; 5]) -> (bool, u32, u32) {
    let mut high = 0;
    let mut inner = 0;
    let mut outer = 0;
    for i in 0..3 {
        let dark = a[i].max(b[i]).min(d[i].max(e[i])).saturating_sub(c[i]);
        let light = c[i].saturating_sub(a[i].min(b[i]).max(d[i].min(e[i])));
        high = high.max(dark.max(light));
        inner = inner.max(b[i].abs_diff(d[i]));
        outer = outer.max(a[i].abs_diff(e[i]));
    }
    let weight = if inner >= 10 && outer >= 40 {
        u32::from(inner)
    } else {
        0
    };
    let broad = 100 * weight < 54 * u32::from(outer);
    (high >= 16, weight, if broad { weight } else { 0 })
}

pub(super) fn measure(
    image: &RgbImage,
    crop: [u32; 4],
    previous: Option<&Sample>,
) -> (Metrics, Sample) {
    let (w, h) = image.dimensions();
    let mut frame = Vec::with_capacity((w.min(192) * h.min(128)) as usize);
    let mut histogram = [0u32; 512];
    let mut green = Color::default();
    let mut blue = Color::default();
    let mut sides = [0; 4];
    let mut perimeter = 0;
    for (x, y) in grid([0, 0, w, h]) {
        let rgb @ [r, g, b] = image.get_pixel(x, y).0;
        frame.push(rgb);
        let bin = rgb
            .into_iter()
            .fold(0, |key, c| key * 8 + usize::from(c >> 5));
        histogram[bin] += 1;
        let on = [
            x * 12 < w,
            (w - 1 - x) * 12 < w,
            y * 12 < h,
            (h - 1 - y) * 12 < h,
        ];
        let border = on.contains(&true);
        perimeter += u32::from(border);
        for (total, present) in sides.iter_mut().zip(on) {
            *total += u32::from(present);
        }
        let peak = g.max(b);
        if peak >= 80 && peak.saturating_sub(r.max(g.min(b))) >= 35.max(peak / 5) {
            let color = if g > b { &mut green } else { &mut blue };
            color.count += 1;
            if border {
                color.border.add(rgb);
                for (total, present) in color.sides.iter_mut().zip(on) {
                    *total += u32::from(present);
                }
            }
        }
    }
    let total = frame.len() as u32;
    let backing = if w.min(h) < 4 {
        None
    } else if green.backing(total, perimeter, sides) {
        Some("green".to_owned())
    } else if blue.backing(total, perimeter, sides) {
        Some("blue".to_owned())
    } else {
        None
    };
    let mut region = Vec::with_capacity(total as usize);
    let mut spread = Spread::default();
    let (mut detail, mut edges, mut soft) = (0, 0, 0);
    let [left, top, width, height] = crop;
    for (x, y) in grid(crop) {
        let rgb = image.get_pixel(x, y).0;
        region.push(rgb);
        spread.add(rgb);
        let mut high = false;
        for (dx, dy) in [(1, 0), (0, 1)] {
            if x < left + 3 * dx
                || x + 3 * dx >= left + width
                || y < top + 3 * dy
                || y + 3 * dy >= top + height
            {
                continue;
            }
            let (fine, strong, broad) = edge([
                image.get_pixel(x - 3 * dx, y - 3 * dy).0,
                image.get_pixel(x - dx, y - dy).0,
                rgb,
                image.get_pixel(x + dx, y + dy).0,
                image.get_pixel(x + 3 * dx, y + 3 * dy).0,
            ]);
            high |= fine;
            edges += strong;
            soft += broad;
        }
        detail += u32::from(high);
    }
    let mut change = 0.;
    let mut cut_candidate = false;
    if let Some(prev) = previous {
        change = difference(&region, &prev.region);
        // A fast pan can change every pixel but usually keeps much of
        // the color distribution. Flashes still need a visual check.
        let lost: u32 = histogram
            .iter()
            .zip(&prev.histogram)
            .map(|(&a, &b)| a.saturating_sub(b))
            .sum();
        cut_candidate = lost * 10 >= total * 6 && difference(&frame, &prev.frame) >= 0.18;
    }
    let metrics = Metrics {
        green: green.count as f32 / total as f32,
        blue: blue.count as f32 / total as f32,
        backing,
        low_contrast: spread.flat(12.),
        fine_detail: detail * 20 >= spread.count,
        soft_edges: soft >= 100 && soft * 2 > edges,
        change,
        cut_candidate,
    };
    (
        metrics,
        Sample {
            frame,
            region,
            histogram,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;
    const FULL: [u32; 4] = [0, 0, 128, 96];

    fn plate(f: impl Fn(u32, u32) -> [u8; 3]) -> RgbImage {
        RgbImage::from_fn(FULL[2], FULL[3], |x, y| Rgb(f(x, y)))
    }

    #[test]
    fn backing_uses_whole_plate_even_with_a_foreground_crop() {
        for (color, name) in [([12, 200, 30], "green"), ([22, 38, 217], "blue")] {
            let image = plate(|x, y| {
                if (30..100).contains(&x) && y > 24 {
                    [140, 80, 52]
                } else {
                    color
                }
            });
            let (m, _) = measure(&image, [50, 50, 20, 20], None);
            assert_eq!(m.backing.as_deref(), Some(name));
            assert!(m.low_contrast);
            assert!(!m.soft_edges && !m.fine_detail);
            assert_eq!(m.change, 0.);
            assert!(!m.cut_candidate);
        }
    }

    #[test]
    fn reject_gradient_horizon_and_center_swatch() {
        let gradient = plate(|_, y| [50 + y as u8, 120, 236]);
        let (m, _) = measure(&gradient, FULL, None);
        assert_eq!(m.blue, 1.);
        assert_eq!(m.backing, None);
        let horizon = plate(|_, y| if y < 74 { [18, 30, 200] } else { [195; 3] });
        assert_eq!(measure(&horizon, FULL, None).0.backing, None);
        let car = plate(|x, y| {
            if (12..116).contains(&x) && (12..84).contains(&y) {
                [0, 225, 0]
            } else {
                [130; 3]
            }
        });
        let (m, _) = measure(&car, FULL, None);
        assert!(m.green > 0.6 && m.backing.is_none());
    }

    #[test]
    fn separate_hard_edges_soft_transitions_and_fine_detail() {
        let hard = plate(|x, _| if x < 64 { [0; 3] } else { [240; 3] });
        let (m, _) = measure(&hard, FULL, None);
        assert!(!m.low_contrast && !m.soft_edges && !m.fine_detail);
        let ramp = plate(|x, _| [(x.saturating_sub(58) * 20).min(240) as u8; 3]);
        assert!(measure(&ramp, FULL, None).0.soft_edges);
        let checker = plate(|x, y| [((x + y) % 2 * 255) as u8; 3]);
        let (m, _) = measure(&checker, FULL, None);
        assert!(m.fine_detail && !m.soft_edges);
    }

    #[test]
    fn local_motion_and_global_scene_change_are_independent() {
        let left = plate(|x, _| if x < 64 { [0; 3] } else { [255; 3] });
        let right = plate(|x, _| if x < 64 { [255; 3] } else { [0; 3] });
        let yellow = plate(|x, y| {
            if x == 0 && y == 0 {
                [255; 3]
            } else {
                [255, 255, 0]
            }
        });
        let pixel = [0, 0, 1, 1];
        let (_, first) = measure(&left, pixel, None);
        let (m, second) = measure(&right, pixel, Some(&first));
        assert!(!m.cut_candidate);
        assert_eq!(m.change, 1.);
        let (m, _) = measure(&yellow, pixel, Some(&second));
        assert!(m.cut_candidate);
        assert_eq!(m.change, 0.);
        assert!(m.low_contrast && !m.soft_edges && !m.fine_detail);
    }
}
