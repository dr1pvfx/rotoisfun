//! Query-local patch flow, inspired by Kroeger et al. (DIS, ECCV 2016).
//! Solve overlapping patches on a shared grid, then densify at spline and
//! feature locations only. A coarse discrete search seeds inverse compositional
//! refinement. There is no full-frame field or variational postprocess.
use crate::model::V;
use anyhow::{Result, ensure};
use image::RgbImage;
use rayon::prelude::*;

const R: i32 = 6;
const SIDE: usize = 2 * R as usize;
const N: usize = SIDE * SIDE;
type Center = [i32; 2];

struct Plane {
    w: i32,
    h: i32,
    data: Vec<u8>,
}

impl Plane {
    fn new(w: i32, h: i32, pixel: impl Fn(usize, usize) -> u8 + Sync) -> Self {
        let mut data = vec![0; (w * h) as usize];
        data.par_chunks_mut(w as usize)
            .with_min_len(16)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, p) in row.iter_mut().enumerate() {
                    *p = pixel(x, y);
                }
            });
        Self { w, h, data }
    }
    fn row(&self, x: i32, y: i32) -> &[u8] {
        let i = (y * self.w + x) as usize;
        &self.data[i..i + SIDE]
    }
    fn center(&self, [x, y]: Center, level: usize) -> Center {
        [
            (x >> level).clamp(R, self.w - R),
            (y >> level).clamp(R, self.h - R),
        ]
    }
}

// Crop around the union of requested samples including room for the search
// and coarse patches. Limit work on large plates by fusing box reduction and
// conversion to luma. Frame-space coordinates remain unchanged at the API.
fn pyramid(
    im: &RgbImage,
    [left, top]: Center,
    [w, h]: Center,
    step: i32,
    search: i32,
) -> Vec<Plane> {
    let stride = im.width() as usize;
    let (rgb, _) = im.as_raw().as_chunks::<3>();
    let luma = |p: &[u8; 3]| 77 * p[0] as u32 + 150 * p[1] as u32 + 29 * p[2] as u32;
    let s = step as usize;
    let mut planes = vec![Plane::new(w, h, |x, y| {
        let i = (top as usize + y * s) * stride + left as usize + x * s;
        if s == 1 {
            return ((luma(&rgb[i]) + 128) >> 8) as u8;
        }
        let mut sum = 0;
        for dy in 0..s {
            sum += rgb[i + dy * stride..][..s].iter().map(luma).sum::<u32>();
        }
        let divisor = 256 * (s * s) as u32;
        ((sum + divisor / 2) / divisor) as u8
    })];
    while search > 8 << (planes.len() - 1) {
        let p = planes.last().unwrap();
        if p.w.min(p.h) < 4 * R {
            break;
        }
        planes.push(Plane::new(p.w / 2, p.h / 2, |x, y| {
            let i = 2 * (x + y * p.w as usize);
            let j = i + p.w as usize;
            ((p.data[i] as u32
                + p.data[i + 1] as u32
                + p.data[j] as u32
                + p.data[j + 1] as u32
                + 2)
                >> 2) as u8
        }));
    }
    planes
}

// Mean-adjusted squared error tolerates small exposure changes. The small
// remaining DC penalty breaks ties between otherwise identical textures.
fn cost(a: &Plane, b: &Plane, [x, y]: Center, dx: i32, dy: i32) -> f32 {
    let mut sum = 0;
    let mut sq = 0;
    for yy in y - R..y + R {
        let src = a.row(x - R, yy);
        let dst = b.row(x + dx - R, yy + dy);
        for (&p, &q) in src.iter().zip(dst) {
            let e = p as i32 - q as i32;
            sum += e;
            sq += e * e;
        }
    }
    sq as f32 - 0.96 * (sum as f32).powi(2) / N as f32
}

// A single coarse minimum often drifts by an entire period on patterned
// fabrics and windows. Keep several distinct hypotheses and test stillness
// at finer levels, where the small distinguishing features are visible.
fn search_patch(a: &[Plane], b: &[Plane], p: Center, search: i32) -> Option<Center> {
    const BEAM: usize = 8;
    const EMPTY: (f32, Center) = (f32::INFINITY, [0, 0]);
    let mut seeds = [EMPTY; BEAM];
    for level in (0..a.len()).rev() {
        let (src, dst) = (&a[level], &b[level]);
        let [x, y] = src.center(p, level);
        let bound = (search + (1 << level) - 1) >> level;
        let coarse = level + 1 == a.len();
        let radius = if coarse { bound.min(10) } else { 1 };
        let range = |pos: i32, len: i32, seed: i32| {
            let lo = (R - pos).max(-bound);
            let hi = (len - R - pos).min(bound);
            let center = (seed * 2).clamp(lo, hi);
            (center - radius).max(lo)..=(center + radius).min(hi)
        };
        let mut next = [EMPTY; BEAM];
        let count = if coarse {
            0
        } else {
            seeds.iter().take_while(|s| s.0.is_finite()).count()
        };
        let stationary = (!seeds[..count].iter().any(|s| s.1 == [0, 0])).then_some(EMPTY);
        for &(_, seed) in seeds[..count].iter().chain(stationary.iter()) {
            let xs = range(x, src.w, seed[0]);
            for dy in range(y, src.h, seed[1]) {
                for dx in xs.clone() {
                    let score = cost(src, dst, [x, y], dx, dy);
                    if score >= next[BEAM - 1].0 {
                        continue;
                    }
                    // Don't spend several seeds on adjacent samples of a single peak.
                    let slot = next
                        .iter()
                        .position(|&(_, v)| (v[0] - dx).abs() <= 1 && (v[1] - dy).abs() <= 1)
                        .unwrap_or(BEAM - 1);
                    if score < next[slot].0 {
                        next[slot] = (score, [dx, dy]);
                        for k in (1..=slot).rev() {
                            if next[k - 1].0 <= next[k].0 {
                                break;
                            }
                            next.swap(k - 1, k);
                        }
                    }
                }
            }
        }
        seeds = next;
    }
    // A repeat pattern can also pass a forward/backward check. Suppress
    // indistinguishable hypotheses in distinct basins at full resolution.
    if seeds[1].0 <= seeds[0].0 * 1.05 + 0.1 * N as f32 {
        return None;
    }
    let guess = seeds[0].1;
    // A one-pixel margin is necessary for interpolation and gradients.
    let [x, y] = [p[0] + guess[0], p[1] + guess[1]];
    (x > R && y > R && x < a[0].w - R && y < a[0].h - R).then_some(guess)
}

#[derive(Clone, Copy)]
struct Match {
    d: V,
    weight: f32,
}

// Fix the template Jacobian for all iterations. Reject aperture-only
// patches via the smaller structure-tensor eigenvalue lower bound.
fn refine(a: &Plane, b: &Plane, [x, y]: Center, [dx, dy]: Center) -> Option<Match> {
    let mut samples = [[0.; 3]; N];
    let (mut xx, mut xy, mut yy, mut sum, mut sq) = (0., 0., 0., 0., 0.);
    for (n, t) in samples.iter_mut().enumerate() {
        let i = ((y - R + n as i32 / SIDE as i32) * a.w + x - R + n as i32 % SIDE as i32) as usize;
        let v = a.data[i] as f32;
        let gx = 0.5 * (a.data[i + 1] as f32 - a.data[i - 1] as f32);
        let gy = 0.5 * (a.data[i + a.w as usize] as f32 - a.data[i - a.w as usize] as f32);
        *t = [v, gx, gy];
        xx += gx * gx;
        xy += gx * gy;
        yy += gy * gy;
        sum += v;
        sq += v * v;
    }
    let det = xx * yy - xy * xy;
    let variance = (sq - sum * sum / N as f32) / N as f32;
    if det <= (xx + yy) * 0.45 * N as f32 || variance < 4. {
        return None;
    }
    let (mut u, mut v) = (0f32, 0f32);
    let mut best = None;
    let mut min_error = f32::INFINITY;
    for _ in 0..5 {
        let (mut ex, mut ey, mut sx, mut sy, mut sum, mut sq) = (0., 0., 0., 0., 0., 0.);
        let (i, j) = (u.floor() as i32, v.floor() as i32);
        let (fx, fy) = (u - i as f32, v - j as f32);
        for (n, &[val, gx, gy]) in samples.iter().enumerate() {
            let k = ((y + dy - R + j + n as i32 / SIDE as i32) * b.w + x + dx - R
                + i
                + n as i32 % SIDE as i32) as usize;
            let l = k + b.w as usize;
            let lerp = |t: usize| (1. - fx) * b.data[t] as f32 + fx * b.data[t + 1] as f32;
            let e = (1. - fy) * lerp(k) + fy * lerp(l) - val;
            ex += e * gx;
            ey += e * gy;
            sx += gx;
            sy += gy;
            sum += e;
            sq += e * e;
        }
        let mean = sum / N as f32;
        let error = sq / N as f32 - 0.96 * mean * mean;
        if error >= min_error {
            break;
        }
        min_error = error;
        best = Some(Match {
            d: [dx as f32 + u, dy as f32 + v],
            weight: 1. / (4. + error.max(0.).sqrt()),
        });
        ex -= mean * sx;
        ey -= mean * sy;
        let du = (xy * ey - yy * ex) / det;
        let dv = (xy * ex - xx * ey) / det;
        u += du;
        v += dv;
        if du * du + dv * dv < 0.0001 || u.abs().max(v.abs()) >= 1. {
            break;
        }
    }
    if min_error > 625. || min_error > 0.42 * variance + 4. {
        None
    } else {
        best
    }
}

fn checked(a: &[Plane], b: &[Plane], p: Center, search: i32) -> Option<Match> {
    let d = search_patch(a, b, p, search)?;
    let forward = refine(&a[0], &b[0], p, d)?;
    let q = [p[0] + d[0], p[1] + d[1]];
    let back = search_patch(b, a, q, search)?;
    let reverse = refine(&b[0], &a[0], q, back)?;
    let e: V = std::array::from_fn(|i| forward.d[i] + reverse.d[i]);
    (e[0] * e[0] + e[1] * e[1] <= 1.5).then_some(forward)
}

fn neighbors([x, y]: V) -> [Center; 4] {
    let x = (x as i32 / R) * R;
    let y = (y as i32 / R) * R;
    [[x, y], [x + R, y], [x, y + R], [x + R, y + R]]
}

fn aggregate(grid: &[Center], field: &[Option<Match>], xy: V) -> Option<V> {
    let samples = neighbors(xy).map(|c| {
        let m = field[grid.binary_search(&c).ok()?]?;
        let weight = (0..2).fold(m.weight, |w, i| {
            w * (1. - (c[i] as f32 - xy[i]).abs() / R as f32).max(0.1)
        });
        Some((m.d, weight))
    });
    // Preserve discontinuities. Select the most strongly supported local
    // motion before blending spatially and photometrically weighted votes.
    let agrees = |a: V, b: V| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) <= 4.;
    let votes = || samples.iter().flatten().copied();
    let support = |d: V| {
        votes()
            .filter(|(v, _)| agrees(*v, d))
            .map(|(_, w)| w)
            .sum::<f32>()
    };
    let (seed, _) = votes().max_by(|a, b| support(a.0).total_cmp(&support(b.0)))?;
    let consensus = votes().filter(|(v, _)| agrees(*v, seed)).count();
    if consensus < 2 {
        return None;
    }
    let mut sum = [0.; 2];
    let mut total = 0.;
    for (d, w) in votes().filter(|(v, _)| agrees(*v, seed)) {
        total += w;
        for i in 0..2 {
            sum[i] += d[i] * w;
        }
    }
    Some(sum.map(|v| v / total))
}

/// Return plate coordinates in input order. Missing entries have insufficient
/// texture, no consistent pair of neighboring votes, or an occlusion.
pub fn track(src: &RgbImage, dst: &RgbImage, points: &[V], search: u32) -> Result<Vec<Option<V>>> {
    ensure!(
        src.dimensions() == dst.dimensions(),
        "patch flow requires matching plate dimensions"
    );
    ensure!((1..=512).contains(&search), "search must be 1..=512");
    let (w, h) = src.dimensions();
    ensure!(w <= 32768 && h <= 32768, "invalid patch flow plate size");
    let (w, h) = (w as i32, h as i32);
    let inside = |[x, y]: V| x >= 0. && y >= 0. && x < w as f32 && y < h as f32;
    let pad = search as i32 * 3 + 2 * R;
    let (mut left, mut top, mut right, mut bottom) = (w, h, 0, 0);
    for &[x, y] in points.iter().filter(|&&p| inside(p)) {
        left = left.min((x as i32 - pad).max(0));
        top = top.min((y as i32 - pad).max(0));
        right = right.max((x as i32 + pad + 1).min(w));
        bottom = bottom.max((y as i32 + pad + 1).min(h));
    }
    if left >= right || top >= bottom {
        return Ok(vec![None; points.len()]);
    }
    let step = (((right - left) * (bottom - top)) as f32 / 4_194_304.)
        .sqrt()
        .ceil() as i32;
    let size = [(right - left) / step, (bottom - top) / step];
    if size[0].min(size[1]) <= 2 * R + 2 {
        return Ok(vec![None; points.len()]);
    }
    let local = |[x, y]: V| {
        [
            (x - left as f32) / step as f32,
            (y - top as f32) / step as f32,
        ]
    };
    let valid = |&[x, y]: &Center| x > R && y > R && x < size[0] - R && y < size[1] - R;
    let mut grid: Vec<_> = points
        .iter()
        .copied()
        .filter(|&p| inside(p))
        .flat_map(|p| neighbors(local(p)))
        .filter(valid)
        .collect();
    grid.sort_unstable();
    grid.dedup();
    if grid.is_empty() {
        return Ok(vec![None; points.len()]);
    }
    let radius = (search as i32 + step - 1) / step;
    let build = |im: &RgbImage| pyramid(im, [left, top], size, step, radius);
    let (a, b) = rayon::join(|| build(src), || build(dst));
    let field: Vec<_> = grid
        .par_iter()
        .map(|&p| checked(&a, &b, p, radius))
        .collect();
    Ok(points
        .iter()
        .map(|&p| {
            if !inside(p) {
                return None;
            }
            let xy = local(p);
            let displacement = aggregate(&grid, &field, xy)?;
            let mut out = p;
            for i in 0..2 {
                let delta = displacement[i] * step as f32;
                if delta.abs() > search as f32 + 0.001 {
                    return None;
                }
                out[i] += delta.clamp(-(search as f32), search as f32);
            }
            inside(out).then_some(out)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn texture(x: f32, y: f32) -> Rgb<u8> {
        let v = 124.
            + 48. * (x * 0.32 + y * 0.13).sin()
            + 29. * (y * 0.37 - x * 0.15).cos()
            + 31. * (x * 0.025 * y).sin() * ((x - y) * 0.07).cos();
        Rgb([v as u8; 3])
    }

    #[test]
    fn separate_motions_and_occlusion() {
        let a = RgbImage::from_fn(384, 192, |x, y| texture(x as f32, y as f32));
        let b = RgbImage::from_fn(384, 192, |x, y| match x {
            0..=139 => texture(x as f32 - 13., y as f32 + 5.),
            140..=229 => Rgb([140; 3]),
            _ => texture(x as f32 + 6., y as f32 - 2.),
        });
        let hits = track(
            &a,
            &b,
            &[[62., 85.], [190., 96.], [314., 88.], [62., 85.]],
            16,
        )
        .unwrap();
        assert_eq!(
            hits,
            [Some([75., 80.]), None, Some([308., 90.]), Some([75., 80.])]
        );
    }

    #[test]
    fn subpixel_recovery() {
        let make = |dx: f32, dy: f32| {
            RgbImage::from_fn(180, 120, |x, y| {
                let (x, y) = (x as f32 - dx, y as f32 - dy);
                let v = 134.
                    + 40. * (x * 0.6).cos()
                    + 22. * (y * 0.5).sin()
                    + 47. * (0.001 * x * y).sin();
                Rgb([v as u8; 3])
            })
        };
        let a = make(0., 0.);
        let b = make(2.35, -1.65);
        let hit = track(&a, &b, &[[85., 68.]], 6).unwrap()[0].unwrap();
        assert!((hit[0] - 87.35).hypot(hit[1] - 66.35) < 0.12, "{hit:?}");
    }

    #[test]
    fn ambiguous_repeats_are_not_evidence() {
        let tiles = RgbImage::from_fn(160, 160, |x, y| {
            Rgb([((x % 4) * 40 + (y % 4) * 30) as u8; 3])
        });
        assert_eq!(track(&tiles, &tiles, &[[80., 80.]], 8).unwrap(), [None]);
    }

    #[test]
    fn large_motion_and_exposure_shift() {
        let make = |dx: u32, dy: u32, offset: u8| {
            RgbImage::from_fn(731, 485, |x, y| {
                let (x, y) = ((x + dx) as f32, (y + dy) as f32);
                let v = 113.
                    + 14. * (x * 0.36).cos()
                    + 9. * (y * 0.59).sin()
                    + 35. * (x * 0.042 + y * 0.016).cos()
                    + 29. * (y * 0.059).sin()
                    + 32. * (x * 0.0004 * y).cos();
                Rgb([v as u8 + offset; 3])
            })
        };
        let a = make(0, 0, 0);
        let b = make(59, 12, 10);
        let hit = track(&a, &b, &[[390., 280.]], 64).unwrap()[0].unwrap();
        assert!((hit[0] - 331.).hypot(hit[1] - 268.) < 0.25, "{hit:?}");
    }

    #[test]
    fn unavailable_or_outside_search() {
        let a = RgbImage::new(120, 80);
        let points = [[60., 40.], [f32::NAN, 0.], [-1., 50.], [120., 40.]];
        assert_eq!(track(&a, &a, &points, 12).unwrap(), [None; 4]);
        assert!(track(&a, &a, &points, 0).is_err());
        assert!(track(&a, &RgbImage::new(120, 79), &points, 8).is_err());
        let a = RgbImage::from_fn(150, 90, |x, y| texture(x as f32, y as f32));
        let b = RgbImage::from_fn(150, 90, |x, y| texture(x as f32 - 15., y as f32 + 6.));
        assert_eq!(track(&a, &b, &points[..1], 3).unwrap(), [None]);
    }
}
