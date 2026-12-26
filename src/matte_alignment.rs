//! Diagnostic plate registration. Locate the strongest isolated color step
//! along a matte normal. A textured plate can supply unrelated edges, and
//! creative holdouts may have no corresponding plate edge. A distance is a
//! review cue, never an instruction to move or snap the spline automatically.
use image::RgbImage;
use serde_json::{Value, json};

const LIMIT: usize = 2048;
type Point = [f32; 2];

#[derive(Default)]
struct Links {
    total: usize,
    // Source index and stride to the other end of the crossing.
    sample: Vec<(usize, usize)>,
    seed: u32,
}

impl Links {
    fn push(&mut self, i: usize, stride: usize) {
        self.total += 1;
        if self.sample.len() < LIMIT {
            self.sample.push((i, stride));
        } else {
            // Fixed-seed reservoir sampling bounds profile work and avoids
            // privileging the top of the frame on a detailed hair matte.
            self.seed ^= self.seed << 13;
            self.seed ^= self.seed >> 17;
            self.seed ^= self.seed << 5;
            let slot = ((self.seed as u64 * self.total as u64) >> 32) as usize;
            if slot < LIMIT {
                self.sample[slot] = (i, stride);
            }
        }
    }

    fn collect(a: &[f32], w: usize) -> Self {
        let mut links = Self {
            seed: 0x9e3779b9,
            ..Self::default()
        };
        for (y, row) in a.chunks_exact(w).enumerate() {
            let start = y * w;
            for x in 1..w {
                if (row[x - 1] >= 0.5) != (row[x] >= 0.5) {
                    links.push(start + x - 1, 1);
                }
            }
            if start + w < a.len() {
                for (x, &v) in row.iter().enumerate() {
                    if (v >= 0.5) != (a[start + w + x] >= 0.5) {
                        links.push(start + x, w);
                    }
                }
            }
        }
        links
    }
}

fn sobel(a: &[f32], i: usize, w: usize) -> Point {
    let gradient = |along: usize, across: usize| {
        let difference = |j: usize| a[j + along] - a[j - along];
        (difference(i - across) + 2. * difference(i) + difference(i + across)) * 0.125
    };
    [gradient(1, w), gradient(w, 1)]
}

// p is in pixel-index coordinates here. Add the half-pixel origin when
// reporting positions in plate coordinates.
fn sample(plate: &RgbImage, [x, y]: Point) -> [f32; 3] {
    let (u, v) = (x.floor() as u32, y.floor() as u32);
    let (fx, fy) = (x - u as f32, y - v as f32);
    let row = |r| {
        let a = plate.get_pixel(u, r);
        let b = plate.get_pixel(u + 1, r);
        std::array::from_fn::<_, 3, _>(|k| a[k] as f32 * (1. - fx) + b[k] as f32 * fx)
    };
    let (top, bottom) = (row(v), row(v + 1));
    std::array::from_fn(|k| top[k] * (1. - fy) + bottom[k] * fy)
}

enum Skip {
    Clipped,
    Weak,
    Ambiguous,
}

struct Measurement {
    xy: Point,
    offset: f32,
}

fn profile(plate: &RgbImage, a: &[f32], i: usize, stride: usize) -> Result<Measurement, Skip> {
    let (w, h) = (plate.width() as usize, plate.height() as usize);
    let (x, y) = (i % w, i / w);
    if x == 0 || y == 0 || (i + stride) % w + 1 >= w || (i + stride) / w + 1 >= h {
        return Err(Skip::Clipped);
    }
    let t = (0.5 - a[i]) / (a[i + stride] - a[i]);
    let p = if stride == 1 {
        [x as f32 + t, y as f32]
    } else {
        [x as f32, y as f32 + t]
    };
    let (g0, g1) = (sobel(a, i, w), sobel(a, i + stride, w));
    let g = std::array::from_fn::<_, 2, _>(|k| g0[k] * (1. - t) + g1[k] * t);
    let strength = g[0].hypot(g[1]);
    if !t.is_finite() || !strength.is_finite() || strength < 0.01 {
        return Err(Skip::Weak);
    }
    let normal = g.map(|v| -v / strength);
    let at = |s: f32| [p[0] + s * normal[0], p[1] + s * normal[1]];
    // Evaluate a ±5 px search with 0.5 px spacing plus support for the
    // derivative and the quadratic fit. Never pad with invented plate pixels.
    for [u, v] in [at(-6.5), at(6.5)] {
        if u < 0. || v < 0. || u >= (w - 1) as f32 || v >= (h - 1) as f32 {
            return Err(Skip::Clipped);
        }
    }
    let rgb = std::array::from_fn::<_, 27, _>(|j| sample(plate, at((j as f32 - 13.) * 0.5)));
    // Binomial-smoothed central difference in display RGB. Equal-luminance
    // changes of hue are still useful evidence in a camera plate.
    let response = std::array::from_fn::<_, 23, _>(|j| {
        let mut norm = 0.;
        for (c, &base) in rgb[j].iter().enumerate() {
            let d = rgb[j + 4][c] - base + 2. * (rgb[j + 3][c] - rgb[j + 1][c]);
            norm += d * d;
        }
        norm.sqrt() * 0.25
    });
    let mut peak = 0;
    for j in 1..response.len() {
        if response[j] > response[peak] {
            peak = j;
        }
    }
    let high = response[peak];
    if high < 12.
        || peak == 0
        || peak == response.len() - 1
        || high * (response.len() as f32) < 1.5 * response.iter().sum::<f32>()
    {
        return Err(Skip::Weak);
    }
    for j in 0..response.len() {
        if j.abs_diff(peak) >= 3
            && response[j] >= 0.65 * high
            && (j == 0 || response[j] >= response[j - 1])
            && (j + 1 == response.len() || response[j] >= response[j + 1])
        {
            return Err(Skip::Ambiguous);
        }
    }
    let (left, right) = (response[peak - 1], response[peak + 1]);
    let curvature = 2. * high - left - right;
    if curvature < 0.01 {
        return Err(Skip::Ambiguous);
    }
    let delta = (right - left) * 0.5 / curvature;
    let offset = (peak as f32 - 11. + delta) * 0.5;
    if offset.abs() > 5. {
        return Err(Skip::Weak);
    }
    Ok(Measurement {
        xy: p.map(|v| v + 0.5),
        offset,
    })
}

fn percentile(v: &[f32], p: f32) -> Option<f32> {
    if v.is_empty() {
        return None;
    }
    let i = (v.len() - 1) as f32 * p;
    let (a, b) = (v[i.floor() as usize], v[i.ceil() as usize]);
    Some(a + (b - a) * i.fract())
}

/// Positive signed offsets point outward, toward lower alpha. Empty or
/// unmeasurable contours have null distances, distinct from zero error.
pub fn measure(a: &[f32], plate: &RgbImage) -> Value {
    let (w, h) = (plate.width() as usize, plate.height() as usize);
    if w == 0 || h == 0 || w.checked_mul(h) != Some(a.len()) {
        return json!({"error":"invalid plate alignment dimensions"});
    }
    let links = Links::collect(a, w);
    let (mut weak, mut ambiguous, mut clipped) = (0usize, 0usize, 0usize);
    let mut offsets = Vec::with_capacity(links.sample.len());
    let mut worst: Option<Measurement> = None;
    for &(i, stride) in &links.sample {
        match profile(plate, a, i, stride) {
            Err(Skip::Weak) => weak += 1,
            Err(Skip::Clipped) => clipped += 1,
            Err(Skip::Ambiguous) => ambiguous += 1,
            Ok(hit) => {
                offsets.push(hit.offset);
                if worst
                    .as_ref()
                    .is_none_or(|old| old.offset.abs() < hit.offset.abs())
                {
                    worst = Some(hit);
                }
            }
        }
    }
    offsets.sort_unstable_by(f32::total_cmp);
    let median_signed = percentile(&offsets, 0.5);
    for v in &mut offsets {
        *v = v.abs();
    }
    offsets.sort_unstable_by(f32::total_cmp);
    json!({
        "candidates":links.sample.len(),"crossings":links.total,"measured":offsets.len(),
        "weak":weak,"clipped":clipped,"ambiguous":ambiguous,
        "median_offset_px":percentile(&offsets,0.5),"p90_offset_px":percentile(&offsets,0.9),
        "median_signed_px":median_signed,
        "worst_xy":worst.as_ref().map(|m|m.xy),
        "worst_offset_px":worst.as_ref().map(|m|m.offset.abs()),
        "worst_signed_px":worst.as_ref().map(|m|m.offset)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn vertical(w: u32, h: u32, edge: f32) -> Vec<f32> {
        (0..w * h)
            .map(|i| {
                // A linear four-pixel alpha ramp gives an exact subpixel crossing.
                (0.5 + (edge - ((i % w) as f32 + 0.5)) / 4.).clamp(0., 1.)
            })
            .collect()
    }

    #[test]
    fn localizes_subpixel_color_steps_and_reports_signed_bias() {
        let (w, h) = (64, 24);
        // Nearly equal luma. Grayscale alone would miss this color edge.
        let plate = RgbImage::from_fn(w, h, |x, _| {
            if x < 30 {
                Rgb([255, 0, 0])
            } else {
                Rgb([0, 130, 0])
            }
        });
        for delta in [-5., -2.5, -1.23, 0., 0.19, 1.5, 3.8, 5.] {
            let a = vertical(w, h, 30. - delta);
            let result = measure(&a, &plate);
            assert_eq!(result["candidates"], 24);
            assert_eq!(result["measured"], 22, "{result}");
            assert_eq!(result["clipped"], 2);
            for (key, expected) in [
                ("median_signed_px", delta),
                ("median_offset_px", delta.abs()),
                ("p90_offset_px", delta.abs()),
                ("worst_signed_px", delta),
            ] {
                assert!(
                    (result[key].as_f64().unwrap() - expected as f64).abs() < 0.09,
                    "{key} expected {expected} for {result}"
                );
            }
            assert!((result["worst_xy"][0].as_f64().unwrap() - (30. - delta as f64)).abs() < 0.001);
        }
    }

    #[test]
    fn outward_sign_tracks_alpha_orientation_for_horizontal_edges() {
        let plate = RgbImage::from_fn(30, 40, |_, y| Rgb([if y < 22 { 200 } else { 20 }; 3]));
        let a: Vec<_> = (0..1200).map(|i| if i < 600 { 0. } else { 1. }).collect();
        let r = measure(&a, &plate);
        assert_eq!(r["median_signed_px"], -2.);
        assert_eq!(r["worst_xy"][1], 20.);
        assert_eq!(r["measured"], 28);
    }

    #[test]
    fn weak_empty_clipped_and_competing_edges_are_not_zero_errors() {
        let a = vertical(48, 20, 24.);
        let flat = RgbImage::from_pixel(48, 20, Rgb([100; 3]));
        let report = measure(&a, &flat);
        assert_eq!(report["weak"], 18);
        assert_eq!(report["measured"], 0);
        assert!(report["median_offset_px"].is_null() && report["worst_xy"].is_null());
        assert_eq!(measure(&[0.; 960], &flat)["candidates"], 0);
        assert_eq!(measure(&vertical(48, 20, 3.), &flat)["clipped"], 20);
        let stripe = RgbImage::from_fn(48, 20, |x, _| {
            Rgb([if (22..26).contains(&x) { 220 } else { 0 }; 3])
        });
        let report = measure(&a, &stripe);
        assert_eq!(report["measured"], 0);
        assert_eq!(report["ambiguous"], 18);
        let distant = RgbImage::from_fn(48, 20, |x, _| Rgb([if x < 30 { 220 } else { 0 }; 3]));
        assert_eq!(measure(&a, &distant)["measured"], 0);
        assert!(measure(&[], &distant)["error"].is_string());
    }

    #[test]
    fn detailed_contours_have_a_deterministic_sample_budget() {
        let a: Vec<_> = (0..256 * 256)
            .map(|i| if i % 16 < 8 { 1. } else { 0. })
            .collect();
        let plate = RgbImage::from_fn(256, 256, |x, _| Rgb([if x % 16 < 8 { 200 } else { 10 }; 3]));
        let report = measure(&a, &plate);
        assert_eq!(report, measure(&a, &plate));
        assert_eq!(report["crossings"], 31 * 256);
        assert_eq!(report["candidates"], LIMIT);
        assert!(report["measured"].as_u64().unwrap() > 1900);
        assert_eq!(report["p90_offset_px"], 0.);
    }
}
