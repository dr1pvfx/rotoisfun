//! Plate-space trimap inspection. Color only this debug copy, never the
//! coverage or the image supplied to a model.
use anyhow::{Result, ensure};
use image::{
    RgbImage,
    codecs::png::{CompressionType, FilterType, PngEncoder},
};
use rayon::prelude::*;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

pub(super) fn write(
    path: &Path,
    plate: &RgbImage,
    base: &[f32],
    labels: &[u8],
    painted: Option<&[f32]>,
    opacity: f32,
) -> Result<()> {
    let (w, h) = (plate.width() as usize, plate.height() as usize);
    let len = w * h;
    ensure!(
        w > 0
            && h > 0
            && base.len() == len
            && labels.len() == len
            && painted.is_none_or(|v| v.len() == len),
        "trimap overlay input size mismatch"
    );
    ensure!(
        (0.0..=1.).contains(&opacity),
        "trimap overlay opacity must be in 0..1"
    );
    let mut image = plate.clone();
    image
        .par_chunks_mut(w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, rgb) in row.chunks_exact_mut(3).enumerate() {
                let i = y * w + x;
                let inside = base[i] >= 0.5;
                // Keep the 50% line a single pixel wide on the foreground side.
                // There is no implicit transition outside the plate.
                let boundary = inside
                    && ((x > 0 && base[i - 1] < 0.5)
                        || (x + 1 < w && base[i + 1] < 0.5)
                        || (y > 0 && base[i - w] < 0.5)
                        || (y + 1 < h && base[i + w] < 0.5));
                let tint = if boundary {
                    [255; 3]
                } else if labels[i] != 128 {
                    continue;
                } else if painted.is_some_and(|p| p[i] > 0.) {
                    [255, 0, 255]
                } else if inside {
                    [0, 255, 0]
                } else {
                    [0, 255, 255]
                };
                for (dst, value) in rgb.iter_mut().zip(tint) {
                    let src = f32::from(*dst);
                    *dst = (src + opacity * (value as f32 - src)).round() as u8;
                }
            }
        });
    let mut file = BufWriter::new(File::create(path)?);
    image.write_with_encoder(PngEncoder::new_with_quality(
        &mut file,
        CompressionType::Fast,
        FilterType::Sub,
    ))?;
    file.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn overlay_distinguishes_bands_paint_and_reference_contour() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("overlay.png");
        let plate = RgbImage::from_pixel(7, 1, Rgb([21, 37, 61]));
        let base = [0., 0., 0.49, 0.5, 0.9, 1., 1.];
        let labels = [0, 128, 128, 128, 128, 255, 255];
        let paint = [1., 0.1, 0., 0., 0., 0., 1.];
        write(&path, &plate, &base, &labels, Some(&paint), 1.).unwrap();
        let out = image::open(&path).unwrap().into_rgb8();
        let expected = [
            [21, 37, 61],
            [255, 0, 255],
            [0, 255, 255],
            [255; 3],
            [0, 255, 0],
            [21, 37, 61],
            [21, 37, 61],
        ];
        assert_eq!(out.as_raw(), expected.as_flattened());
        write(&path, &plate, &base, &labels, None, 0.5).unwrap();
        let half = image::open(&path).unwrap().into_rgb8();
        assert_eq!(half.get_pixel(1, 0).0, [11, 146, 158]);
        assert_eq!(half.get_pixel(3, 0).0, [138, 146, 158]);
        write(&path, &plate, &base, &labels, Some(&paint), 0.).unwrap();
        assert_eq!(image::open(path).unwrap().into_rgb8(), plate);
    }

    #[test]
    fn bad_overlay_requests_never_create_a_file() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("bad.png");
        let plate = RgbImage::new(1, 1);
        assert!(write(&path, &plate, &[1.], &[], None, 1.).is_err());
        assert!(write(&path, &plate, &[1.], &[128], Some(&[]), 1.).is_err());
        assert!(write(&path, &plate, &[1.], &[128], None, f32::NAN).is_err());
        assert!(!path.exists());
    }
}
