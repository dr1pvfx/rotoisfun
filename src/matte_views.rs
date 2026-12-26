//! Diagnostic displays for rendered alpha planes. All compositing here
//! uses the same display RGB values as black/white review. Neither the source
//! file nor the linear coverage values are changed.
use anyhow::{Result, bail, ensure};
use image::RgbImage;
use rayon::prelude::*;

type Color = [u8; 3];

/// Match the two endpoints of the 16-bit PNG quantizer. Accumulating shutter
/// samples can otherwise turn a solid core orange through roundoff alone.
fn density(a: f32) -> Color {
    let code = (a * 65535. + 0.5) as u16;
    if code == 0 {
        [0; 3]
    } else if a < 0.1 {
        [147, 84, 255]
    } else if a < 0.9 {
        mix([0, 106, 146], [65, 245, 225], (a - 0.1) / 0.8)
    } else if code < u16::MAX {
        [255, 139, 43]
    } else {
        [255; 3]
    }
}

fn mix(bg: Color, fg: Color, a: f32) -> Color {
    std::array::from_fn(|i| (bg[i] as f32 * (1. - a) + fg[i] as f32 * a).round() as u8)
}

const OUTER: Color = [41, 216, 255];
const MIDDLE: Color = [255, 241, 53];
const INNER: Color = [255, 106, 92];

/// Fractional distance in pixels to the nearest axial crossing. A flat
/// half-transparent patch has no crossing. A step crosses exactly halfway
/// between the two pixel centers. Never infer transparency off the plate.
fn crossing(a: f32, lo: f32, hi: f32, level: f32) -> f32 {
    if lo >= level || hi < level {
        return 0.;
    }
    let neighbor = if a >= level { lo } else { hi };
    let distance = (level - a) / (neighbor - a);
    // Keep a bright center with a smooth subpixel falloff on each side.
    1. - distance * distance * distance
}

fn edges(plate: Color, alpha: &[f32], w: usize, x: usize, i: usize) -> Color {
    let a = alpha[i];
    let left = alpha[if x > 0 { i - 1 } else { i }];
    let right = alpha[if x + 1 < w { i + 1 } else { i }];
    let above = alpha[if i >= w { i - w } else { i }];
    let below = alpha[if i + w < alpha.len() { i + w } else { i }];
    let lo = a.min(left).min(right).min(above).min(below);
    let hi = a.max(left).max(right).max(above).max(below);
    let mut color = plate.map(|c| c / 2);
    // Draw the half-coverage contour last so it wins on hard silhouettes
    // where all three guides occupy the same two pixels.
    for (level, ink, opacity) in [(0.1, OUTER, 0.8), (0.9, INNER, 0.8), (0.5, MIDDLE, 1.)] {
        let amount = crossing(a, lo, hi, level) * opacity;
        if amount > 0. {
            color = mix(color, ink, amount);
        }
    }
    color
}

pub fn apply(rgb: &mut RgbImage, alpha: &[f32], view: &str, split_x: usize) -> Result<()> {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    ensure!(
        w > 0 && h > 0 && w * h == alpha.len(),
        "matte and plate dimensions must match"
    );
    let (pixels, _) = rgb.as_mut().as_chunks_mut::<3>();
    // Resolve the view once, outside the pixel loop. Each scanline owns its
    // destination. Contours need only read access to adjacent alpha rows.
    let rows = pixels[..alpha.len()].par_chunks_mut(w).enumerate();
    match view {
        "edges" => rows.for_each(|(y, row)| {
            for (x, pixel) in row.iter_mut().enumerate() {
                *pixel = edges(*pixel, alpha, w, x, y * w + x);
            }
        }),
        "density" | "inverse" => {
            let inverse = view == "inverse";
            rows.for_each(|(y, row)| {
                for (p, &a) in row.iter_mut().zip(&alpha[y * w..]) {
                    *p = if inverse {
                        [((1. - a) * 255.).round() as u8; 3]
                    } else {
                        density(a)
                    };
                }
            });
        }
        "checker" | "gray" | "split" => {
            let start = if view == "split" { split_x } else { 0 };
            let checker = view == "checker";
            let bg = if view == "gray" {
                [128; 3]
            } else {
                [255, 0, 175]
            };
            rows.for_each(|(y, row)| {
                for (x, p) in row.iter_mut().enumerate().skip(start) {
                    let bg = if checker {
                        [if (x / 24 + y / 24) % 2 == 0 { 64 } else { 192 }; 3]
                    } else {
                        bg
                    };
                    *p = mix(bg, *p, alpha[y * w + x].clamp(0., 1.));
                }
            });
        }
        _ => bail!("unknown matte review view {view:?}"),
    }
    Ok(())
}

/// Paint directly into the destination, without a second RGB scratch frame.
fn pair(
    rgb: &mut RgbImage,
    a: &[f32],
    b: &[f32],
    paint: impl Fn(f32, f32) -> Color + Sync,
) -> Result<()> {
    let w = rgb.width() as usize;
    let h = rgb.height() as usize;
    ensure!(
        w > 0 && h > 0 && w * h == a.len() && a.len() == b.len(),
        "both mattes must match the comparison dimensions"
    );
    let (pixels, _) = rgb.as_mut().as_chunks_mut::<3>();
    pixels[..a.len()]
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            for ((pixel, &current), &reference) in row.iter_mut().zip(&a[y * w..]).zip(&b[y * w..])
            {
                *pixel = paint(current.clamp(0., 1.), reference.clamp(0., 1.));
            }
        });
    Ok(())
}

const EXCESS: Color = [255, 74, 114];
const MISSING: Color = [26, 231, 254];

/// Signed A minus B, relative to a dim silhouette of the shared coverage.
/// A square-root lift makes changes in faint hair or fringe pixels visible.
pub fn difference(rgb: &mut RgbImage, a: &[f32], b: &[f32]) -> Result<()> {
    pair(rgb, a, b, |a, b| {
        let base = [(a.min(b) * 68.).round() as u8; 3];
        let color = if a > b { EXCESS } else { MISSING };
        mix(base, color, (2. * (a - b).abs().sqrt()).min(1.))
    })
}

const A_ONLY: Color = [255, 179, 48];
const B_ONLY: Color = [21, 211, 190];
const SHARED: Color = [255, 47, 201];

/// The magenta contribution is min(A,B), matching the soft overlap metric.
/// All weights sum to max(A,B), so translucent regions retain their density.
pub fn overlap(rgb: &mut RgbImage, a: &[f32], b: &[f32]) -> Result<()> {
    pair(rgb, a, b, |a, b| {
        let shared = a.min(b);
        let residual = (a - b).abs();
        let unique = if a > b { A_ONLY } else { B_ONLY };
        std::array::from_fn(|i| {
            (SHARED[i] as f32 * shared + unique[i] as f32 * residual).round() as u8
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn row(view: &str, values: &[f32]) -> Vec<Color> {
        let mut image = RgbImage::from_pixel(values.len() as u32, 1, Rgb([100, 50, 200]));
        apply(&mut image, values, view, values.len() / 2).unwrap();
        image.pixels().map(|p| p.0).collect()
    }

    #[test]
    fn composites_preserve_opaque_plate_and_use_straight_alpha_once() {
        let plate = [100, 50, 200];
        assert_eq!(
            row("gray", &[0., 0.5, 1.]),
            [[128; 3], [114, 89, 164], plate]
        );
        assert_eq!(
            row("split", &[0., 0., 0., 0.5, 1.]),
            [plate, plate, [255, 0, 175], [178, 25, 188], plate]
        );
        assert_eq!(row("inverse", &[0., 0.5, 1.]), [[255; 3], [128; 3], [0; 3]]);
    }

    #[test]
    fn checker_is_registered_in_plate_pixels() {
        let mut image = RgbImage::new(25, 25);
        apply(&mut image, &[0.; 25 * 25], "checker", 0).unwrap();
        for (x, y, level) in [
            (0, 0, 64),
            (23, 23, 64),
            (24, 0, 192),
            (0, 24, 192),
            (24, 24, 64),
        ] {
            assert_eq!(image.get_pixel(x, y).0, [level; 3]);
        }
    }

    #[test]
    fn density_reveals_residue_smaller_than_one_display_code() {
        assert_eq!(density(0.25 / 65535.), [0; 3]);
        assert_eq!(density(1. - 0.25 / 65535.), [255; 3]);
        let d = row(
            "density",
            &[0., 1. / 65535., 0.1, 0.5, 0.9, 1. - 1. / 65535., 1.],
        );
        assert_eq!(d[0], [0; 3]);
        assert_eq!(d[1], [147, 84, 255]);
        assert_eq!(d[2], [0, 106, 146]);
        assert!(d[3][1] > d[2][1]);
        assert_eq!(d[4], [255, 139, 43]);
        assert_eq!(d[4], d[5]);
        assert_eq!(d[6], [255; 3]);
    }

    #[test]
    fn contour_marks_crossings_without_flat_fills_or_false_image_borders() {
        let base = [50, 25, 100];
        for level in [0., 0.1, 0.5, 0.9, 1.] {
            assert_eq!(row("edges", &[level; 3]), [base; 3]);
        }
        let guides = row("edges", &[0., 0.1, 0.25, 0.5, 0.75, 0.9, 1.]);
        assert_eq!(guides[1], mix(base, OUTER, 0.8));
        assert_eq!(guides[3], MIDDLE);
        assert_eq!(guides[5], mix(base, INNER, 0.8));
        let step = row("edges", &[0., 0., 1., 1.]);
        assert_eq!((step[0], step[3]), (base, base));
        assert!(step[1][0] > 220 && step[2][1] > 200);
        let mut vertical = RgbImage::from_pixel(1, 4, Rgb([100, 50, 200]));
        apply(&mut vertical, &[0., 0., 1., 1.], "edges", 0).unwrap();
        assert_eq!(vertical.pixels().map(|p| p.0).collect::<Vec<_>>(), step);
    }

    #[test]
    fn signed_differences_reveal_small_errors_and_keep_common_silhouette() {
        let mut image = RgbImage::from_pixel(6, 1, Rgb([75; 3]));
        difference(
            &mut image,
            &[0., 1., 0.5, 1., 0., 1. / 255.],
            &[0., 1., 0.5, 0., 1., 0.],
        )
        .unwrap();
        let pixels: Vec<_> = image.pixels().map(|p| p.0).collect();
        assert_eq!(pixels[..5], [[0; 3], [68; 3], [34; 3], EXCESS, MISSING]);
        assert!(pixels[5][0] > 28 && pixels[5][0] < 36);
    }

    #[test]
    fn overlap_preserves_soft_coverage_with_both_inputs() {
        let mut image = RgbImage::from_pixel(3, 2, Rgb([255; 3]));
        overlap(
            &mut image,
            &[0., 1., 0., 1., 0.5, 0.25],
            &[0., 0., 1., 1., 0.5, 0.75],
        )
        .unwrap();
        let pixels: Vec<_> = image.pixels().map(|p| p.0).collect();
        assert_eq!(pixels[..4], [[0; 3], A_ONLY, B_ONLY, SHARED]);
        assert_eq!(pixels[4], [128, 24, 101]);
        assert_eq!(pixels[5], [74, 117, 145]);
    }

    #[test]
    fn invalid_request_is_atomic() {
        let mut image = RgbImage::from_pixel(1, 1, Rgb([3; 3]));
        assert!(apply(&mut image, &[], "edges", 0).is_err());
        assert!(apply(&mut image, &[0.], "bogus", 0).is_err());
        assert!(difference(&mut image, &[], &[1.]).is_err());
        assert!(overlap(&mut image, &[0.], &[]).is_err());
        assert_eq!(image.get_pixel(0, 0).0, [3; 3]);
    }
}
