//! Luma-guided matte refinement using local linear regression
//! (He, Sun & Tang, Guided Image Filtering, TPAMI 2013).
use crate::{media, model::Project};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    raster: String,
    radius: Option<usize>,
    epsilon: Option<f32>,
}

/// Two separable sliding sums, with truncated windows at frame boundaries.
pub(crate) fn mean(values: &[f32], width: usize, radius: usize) -> Vec<f32> {
    let mut dst = vec![0.; values.len()];
    dst.par_chunks_mut(width)
        .zip(values.par_chunks(width))
        .for_each(|(out, row)| {
            let mut sum: f64 = row[..radius.min(width)].iter().map(|&v| v as f64).sum();
            for (x, v) in out.iter_mut().enumerate() {
                if x + radius < width {
                    sum += row[x + radius] as f64
                }
                if x > radius {
                    sum -= row[x - radius - 1] as f64
                }
                *v = (sum / ((x + radius + 1).min(width) - x.saturating_sub(radius)) as f64) as f32;
            }
        });
    let height = values.len() / width;
    let mut out = vec![0.; values.len()];
    let mut sums = vec![0f64; width];
    for y in 0..height + radius {
        let n = ((y + 1).min(height) - y.saturating_sub(2 * radius)) as f64;
        for (x, s) in sums.iter_mut().enumerate() {
            if y < height {
                *s += dst[y * width + x] as f64
            }
            if y > 2 * radius {
                *s -= dst[(y - 2 * radius - 1) * width + x] as f64
            }
            if y >= radius {
                out[(y - radius) * width + x] = (*s / n) as f32
            }
        }
    }
    out
}
pub(crate) fn filter(guide: &[f32], alpha: &[f32], w: usize, r: usize, eps: f32) -> Vec<f32> {
    let avg = |v: &[f32]| mean(v, w, r);
    let g = avg(guide);
    let m = avg(alpha);
    let square = avg(&guide.iter().map(|v| v * v).collect::<Vec<_>>());
    let mut a = avg(&guide
        .iter()
        .zip(alpha)
        .map(|(i, p)| i * p)
        .collect::<Vec<_>>());
    let mut b = vec![0.; g.len()];
    for j in 0..g.len() {
        let variance = (square[j] - g[j] * g[j]).max(0.);
        a[j] = (a[j] - g[j] * m[j]) / (variance + eps);
        b[j] = m[j] - a[j] * g[j];
    }
    drop((g, m, square));
    let a = avg(&a);
    let b = avg(&b);
    (0..guide.len())
        .map(|j| (guide[j] * a[j] + b[j]).clamp(0., 1.))
        .collect()
}
pub(crate) fn luminance(plate: &image::RgbImage) -> Vec<f32> {
    plate
        .pixels()
        .map(|c| (0.2126 * c[0] as f32 + 0.7152 * c[1] as f32 + 0.0722 * c[2] as f32) / 255.)
        .collect()
}
fn refine(guide: &[f32], alpha: &[f32], w: usize, r: usize, eps: f32) -> Vec<u16> {
    filter(guide, alpha, w, r, eps)
        .into_iter()
        .map(|a| (a * 65535.).round() as u16)
        .collect()
}
pub fn run(p: &mut Project, options: serde_json::Value, dir: &Path) -> Result<()> {
    let opts: Settings = serde_json::from_value(options)?;
    let radius = opts.radius.unwrap_or(5);
    let eps = opts.epsilon.unwrap_or(0.001);
    ensure!(
        (1..=128).contains(&radius) && (0.000001..=1.).contains(&eps),
        "radius 1..128 and epsilon 0.000001..1"
    );
    let idx = p
        .rasters
        .iter()
        .position(|v| v.id == opts.raster)
        .context("unknown raster to refine")?;
    let raster = &p.rasters[idx];
    ensure!(
        raster.first == p.first && raster.last == p.last,
        "guided input must span the project"
    );
    for f in p.first..=p.last {
        let alpha = media::mask(p, raster, f)?;
        let guide = luminance(&media::plate(p, f)?);
        let coverage = refine(&guide, &alpha, p.width as usize, radius, eps);
        let img = image::ImageBuffer::<image::Luma<u16>, _>::from_raw(p.width, p.height, coverage)
            .context("invalid matte size")?;
        img.save(dir.join(format!("alpha.{f:04}.png")))?;
    }
    p.rasters[idx].enabled = false;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refine_preserves_a_high_contrast_boundary() {
        let edge = vec![0., 0., 0., 1., 1., 1.];
        assert_eq!(mean(&edge, 3, 7), vec![0.5; 6]);
        let result = refine(&edge, &edge, 3, 2, 0.001);
        assert!(result[0] < 256 && result[5] > 65000);
        let uniform = refine(&[0.5; 6], &edge, 3, 2, 0.001);
        assert_eq!(uniform, vec![32768; 6]);
    }
}
