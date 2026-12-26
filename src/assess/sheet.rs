//! Numbered, chronological plate thumbnails for visual shot review.
use image::{ExtendedColorType, Rgb, RgbImage, imageops};

pub(super) const PAGE_SIZE: usize = 12;
const GAP: u32 = 6;
const HEADER: u32 = 24;
const MAX_WIDTH: u32 = 1200;
const MAX_HEIGHT: u32 = 900;
const MIN_CELL: u32 = 142; // 11 signed digits, each 10 pixels plus spacing, with side margins
const BACKGROUND: Rgb<u8> = Rgb([16, 20, 25]);
const INK: Rgb<u8> = Rgb([224, 240, 246]);

pub(super) struct Sheet {
    crop: [u32; 4],
    canvas: RgbImage,
    columns: u32,
    thumb: (u32, u32),
    index: u32,
}

impl Sheet {
    pub(super) fn new(crop: [u32; 4], count: usize) -> Self {
        debug_assert!((1..=PAGE_SIZE).contains(&count));
        let [_, _, w, h] = crop;
        // Maximize visible plate area for this aspect ratio and page length.
        // Leave enough width for the longest signed frame number in every cell.
        let count = count as u32;
        let max_columns = (MAX_WIDTH - GAP) / (MIN_CELL + GAP);
        let (columns, rows, width, height) = (1..=count.min(max_columns))
            .map(|columns| {
                let rows = count.div_ceil(columns);
                let max_w = (MAX_WIDTH - GAP) / columns - GAP;
                let max_h = (MAX_HEIGHT - GAP) / rows - GAP - HEADER;
                let scale = (max_w as f64 / w as f64).min(max_h as f64 / h as f64);
                let width = ((w as f64 * scale).round() as u32).max(1);
                let height = ((h as f64 * scale).round() as u32).max(1);
                (columns, rows, width, height)
            })
            .max_by_key(|&(_, _, width, height)| width * height)
            .unwrap();
        let canvas = RgbImage::from_pixel(
            GAP + columns * (width.max(MIN_CELL) + GAP),
            GAP + rows * (height + HEADER + GAP),
            BACKGROUND,
        );
        Self {
            crop,
            canvas,
            columns,
            thumb: (width, height),
            index: 0,
        }
    }

    pub(super) fn push(&mut self, frame: i32, plate: &RgbImage) {
        let [x, y, w, h] = self.crop;
        let (width, height) = self.thumb;
        let cell = width.max(MIN_CELL);
        let left = GAP + (self.index % self.columns) * (cell + GAP);
        let top = GAP + (self.index / self.columns) * (height + HEADER + GAP);
        let view = imageops::crop_imm(plate, x, y, w, h);
        let rgb = if width > w || height > h {
            imageops::resize(&*view, width, height, imageops::FilterType::Nearest)
        } else {
            imageops::thumbnail(&*view, width, height)
        };
        imageops::replace(
            &mut self.canvas,
            &rgb,
            (left + (cell - width) / 2).into(),
            (top + HEADER).into(),
        );
        // Labels occupy their own strip so even the top edge of the crop is visible.
        label(&mut self.canvas, frame, left, top, cell);
        self.index += 1;
    }

    pub(super) fn png(self) -> anyhow::Result<Vec<u8>> {
        let (w, h) = self.canvas.dimensions();
        crate::media::png(&self.canvas, w, h, ExtendedColorType::Rgb8)
    }
}

fn label(canvas: &mut RgbImage, frame: i32, x: u32, y: u32, width: u32) {
    // Five bits per row, doubled to 10 × 14 pixels. No system font dependency.
    const DIGITS: [[u8; 7]; 10] = [
        [14, 17, 19, 21, 25, 17, 14],
        [4, 12, 4, 4, 4, 4, 14],
        [14, 17, 1, 2, 4, 8, 31],
        [30, 1, 1, 14, 1, 1, 30],
        [2, 6, 10, 18, 31, 2, 2],
        [31, 16, 16, 30, 1, 1, 30],
        [14, 16, 16, 30, 17, 17, 14],
        [31, 1, 2, 4, 8, 8, 8],
        [14, 17, 17, 14, 17, 17, 14],
        [14, 17, 17, 15, 1, 1, 14],
    ];
    for row in y..y + HEADER {
        for col in x..x + width {
            canvas.put_pixel(col, row, Rgb([35, 44, 54]));
        }
    }
    for (i, c) in frame.to_string().bytes().enumerate() {
        let bits = if c == b'-' {
            [0, 0, 0, 31, 0, 0, 0]
        } else {
            DIGITS[(c - b'0') as usize]
        };
        for row in 0..14 {
            for col in 0..10 {
                if bits[row as usize / 2] & (16 >> (col / 2)) != 0 {
                    canvas.put_pixel(x + 6 + 12 * i as u32 + col, y + 5 + row, INK);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_frames_in_reading_order_with_signed_labels_outside_the_image() {
        let mut sheet = Sheet::new([2, 1, 16, 9], 5);
        let (w, h) = sheet.thumb;
        let columns = sheet.columns;
        let mut frame = RgbImage::new(20, 12);
        for i in 0..5 {
            for y in 1..10 {
                for x in 2..18 {
                    frame.put_pixel(x, y, Rgb([i, 50, 90]));
                }
            }
            sheet.push(i32::from(i) - 1, &frame);
        }
        let png = image::load_from_memory(&sheet.png().unwrap())
            .unwrap()
            .to_rgb8();
        assert_eq!(*png.get_pixel(GAP + 6, GAP + 11), INK); // minus sign
        for i in 0..5 {
            let x = GAP + (i % columns) * (w + GAP);
            let y = GAP + (i / columns) * (h + HEADER + GAP) + HEADER;
            let color = Rgb([i as u8, 50, 90]);
            assert_eq!(*png.get_pixel(x, y), color);
            assert_eq!(*png.get_pixel(x + w - 1, y + h - 1), color);
        }
    }

    #[test]
    fn full_portrait_wide_and_thin_pages_stay_bounded() {
        for (w, h) in [(720, 1280), (1280, 720), (1, 3000), (3000, 1)] {
            let plate = RgbImage::new(w, h);
            let mut sheet = Sheet::new([0, 0, w, h], PAGE_SIZE);
            for _ in 0..PAGE_SIZE {
                sheet.push(i32::MIN, &plate);
            }
            assert!(sheet.canvas.width() <= 1200 && sheet.canvas.height() <= 900);
            let (tw, th) = sheet.thumb;
            assert!((tw * h).abs_diff(th * w) <= w.max(h));
        }
    }
}
