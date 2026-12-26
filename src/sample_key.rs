//! Two-point key on the same display RGB that the artist inspects.
//! Project onto a local background-to-foreground color ramp with fixed
//! coefficients for the whole interval. Re-fitting every frame causes flicker.
use crate::{media, model::Project};
use anyhow::{Result, ensure};
use image::{ImageBuffer, Luma, RgbImage};
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Key {
    /// Explicit values are normalized RGB. Alternatively sample two patches.
    background: Option<[f32; 3]>,
    foreground: Option<[f32; 3]>,
    sample: Option<Sample>,
    weights: Option<[f32; 3]>,
    low: Option<f32>,
    high: Option<f32>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    frame: i32,
    background: [u32; 2],
    foreground: [u32; 2],
    #[serde(default)]
    radius: u32,
}
fn patch(plate: &RgbImage, [x, y]: [u32; 2], r: u32) -> Result<[f32; 3]> {
    ensure!(
        r <= 64
            && x >= r
            && y >= r
            && x < plate.width().saturating_sub(r)
            && y < plate.height().saturating_sub(r),
        "sample with radius 0..64 must fit fully inside plate"
    );
    let mut sum = [0_u32; 3];
    for yy in y - r..=y + r {
        for xx in x - r..=x + r {
            for (s, v) in sum.iter_mut().zip(plate.get_pixel(xx, yy).0) {
                *s += v as u32;
            }
        }
    }
    Ok(sum.map(|x| x as f32 / (255 * (2 * r + 1).pow(2)) as f32))
}

impl Key {
    fn ramp(&self, p: &Project) -> Result<impl Fn([u8; 3]) -> u16 + use<>> {
        let (bg, fg) = match (&self.sample, self.background, self.foreground) {
            (Some(s), None, None) => {
                let rgb = media::plate(p, s.frame)?;
                (
                    patch(&rgb, s.background, s.radius)?,
                    patch(&rgb, s.foreground, s.radius)?,
                )
            }
            (None, Some(b), Some(f)) => (b, f),
            _ => anyhow::bail!("choose sample or both background and foreground RGB"),
        };
        let w = self.weights.unwrap_or([0.2126, 0.7152, 0.0722]);
        let low = self.low.unwrap_or(0.);
        let high = self.high.unwrap_or(1.);
        ensure!(
            bg.into_iter()
                .chain(fg)
                .chain(w)
                .all(|x| (0.0..=1.0).contains(&x))
                && low >= 0.
                && low < high
                && high <= 1.
                && high - low >= 1. / 65535.,
            "sample_key requires RGB and weights in 0..1 and a nonempty 0 <= low < high <= 1 ramp"
        );
        let delta: [f32; 3] = std::array::from_fn(|i| fg[i] - bg[i]);
        let denom: f32 = (0..3).map(|i| w[i] * delta[i].powi(2)).sum();
        ensure!(
            denom > 1e-6,
            "sample colors have insufficient contrast on the selected channels"
        );
        let factor: [f32; 3] = std::array::from_fn(|i| delta[i] * w[i] / denom);
        Ok(move |rgb: [u8; 3]| {
            let t: f32 = (0..3)
                .map(|i| factor[i] * (f32::from(rgb[i]) / 255. - bg[i]))
                .sum();
            (((t - low) / (high - low)).clamp(0., 1.) * 65535.).round() as u16
        })
    }
}
pub fn run(p: &Project, opts: serde_json::Value, out: &Path) -> Result<()> {
    let key: Key = serde_json::from_value(opts)?;
    let ramp = key.ramp(p)?;
    for frame in p.first..=p.last {
        let plate = media::plate(p, frame)?;
        let mask = ImageBuffer::from_fn(p.width, p.height, |x, y| {
            Luma([ramp(plate.get_pixel(x, y).0)])
        });
        mask.save(out.join(format!("alpha.{frame:04}.png")))?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn inverse_and_channel_projection() {
        let p = media::create(None, (None, None), 1, None, None, String::new()).unwrap();
        let k: Key = serde_json::from_value(
            json!({"foreground":[0,0,0],"background":[1,1,1],"weights":[0,0,1]}),
        )
        .unwrap();
        let f = k.ramp(&p).unwrap();
        assert_eq!(f([255, 0, 0]), 65535);
        assert_eq!(f([255, 255, 255]), 0);
        assert_eq!(f([7, 10, 128]), 127 * 257);
        let k: Key =
            serde_json::from_value(json!({"foreground":[0,0,0],"background":[0,0,0]})).unwrap();
        assert!(k.ramp(&p).is_err());
    }
    #[test]
    fn calibration_patches_must_fit() {
        let rgb = RgbImage::from_pixel(5, 5, image::Rgb([255, 0, 0]));
        assert_eq!(patch(&rgb, [2, 2], 2).unwrap(), [1., 0., 0.]);
        assert!(patch(&rgb, [3, 2], 2).is_err());
    }
}
