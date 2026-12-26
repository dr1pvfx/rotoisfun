//! Frame-local matte diagnostics. Positions are zero-based plate pixels.
//! Shape connectivity, contour length and comparisons use the 50% contour.
//! Fractional statistics and residuals use the original floating-point coverage.
use serde_json::{Value, json};

const EXAMPLES: usize = 4;
const RADIUS: usize = 3;

fn normalized(a: f32) -> f32 {
    if a.is_finite() { a.clamp(0., 1.) } else { 0. }
}

fn core(a: f32) -> bool {
    a >= 0.5 && a.is_finite()
}

// Use complementary connectivities to avoid treating a diagonal of foreground
// pixels AND the diagonal gap through it as connected. Join runs in adjacent
// rows and retire components as soon as they leave the frontier. Scratch
// space is proportional to the row width even for a plate full of specks.
#[derive(Clone, Copy)]
struct Label {
    parent: usize,
    next: usize,
    xy: [usize; 2],
    area: usize,
    foreground: bool,
    border: bool,
}

struct Run {
    left: usize,
    right: usize, // exclusive
    label: usize,
}

fn root(labels: &mut [Label], mut i: usize) -> usize {
    while labels[i].parent != i {
        labels[i].parent = labels[labels[i].parent].parent;
        i = labels[i].parent;
    }
    i
}

fn join(labels: &mut [Label], first: usize, second: usize) {
    let (mut a, mut b) = (root(labels, first), root(labels, second));
    if a == b {
        return;
    }
    if labels[a].area < labels[b].area {
        std::mem::swap(&mut a, &mut b);
    }
    labels[b].parent = a;
    let other = labels[b];
    let target = &mut labels[a];
    target.area += other.area;
    target.border |= other.border;
    if (other.xy[1], other.xy[0]) < (target.xy[1], target.xy[0]) {
        target.xy = other.xy;
    }
}

#[derive(Default)]
struct Topology {
    components: usize,
    holes: usize,
    islands: usize,
    pinholes: usize,
    island_samples: Vec<Value>,
    pinhole_samples: Vec<Value>,
}

impl Topology {
    fn finish(&mut self, label: Label, limit: usize) {
        let (total, small, samples) = if label.foreground {
            (
                &mut self.components,
                &mut self.islands,
                &mut self.island_samples,
            )
        } else if !label.border {
            (
                &mut self.holes,
                &mut self.pinholes,
                &mut self.pinhole_samples,
            )
        } else {
            return;
        };
        *total += 1;
        if label.area <= limit {
            *small += 1;
            if samples.len() < EXAMPLES {
                samples.push(json!({"xy":label.xy,"pixels":label.area}));
            }
        }
    }
}

#[derive(Default)]
struct Frontier {
    prev: Vec<Run>,
    row: Vec<Run>,
    labels: Vec<Label>,
    carry: Vec<Label>,
    topology: Topology,
}

impl Frontier {
    fn advance(&mut self, limit: usize) {
        let mut first = 0;
        for r in &self.row {
            while first < self.prev.len() && self.prev[first].right < r.left {
                first += 1;
            }
            let fg = self.labels[r.label].foreground;
            for above in &self.prev[first..] {
                if above.left > r.right {
                    break;
                }
                if self.labels[above.label].foreground != fg {
                    continue;
                }
                // Touching endpoints of half-open spans imply a diagonal.
                if fg || (r.left < above.right && above.left < r.right) {
                    join(&mut self.labels, r.label, above.label);
                }
            }
        }
        self.carry.clear();
        for r in &mut self.row {
            let i = root(&mut self.labels, r.label);
            let label = &mut self.labels[i];
            if label.next == usize::MAX {
                label.next = self.carry.len();
                self.carry.push(Label {
                    parent: label.next,
                    next: usize::MAX,
                    ..*label
                });
            }
            r.label = label.next;
        }
        for (i, &label) in self.labels.iter().enumerate() {
            if label.parent == i && label.next == usize::MAX {
                self.topology.finish(label, limit);
            }
        }
        std::mem::swap(&mut self.labels, &mut self.carry);
        std::mem::swap(&mut self.prev, &mut self.row);
        self.row.clear();
    }
}

#[derive(Default)]
struct Extent {
    bbox: Option<[usize; 4]>,
    border_sides: [bool; 4],
    border_pixels: usize,
    border_length: usize,
    pixels: usize,
}

impl Extent {
    fn record(&mut self, x: usize, end: usize, y: usize, w: usize, h: usize) -> bool {
        let bounds = self.bbox.get_or_insert([x, y, end, y + 1]);
        bounds[0] = bounds[0].min(x);
        bounds[2] = bounds[2].max(end);
        bounds[3] = y + 1;
        self.pixels += end - x;
        let sides = [x == 0, y == 0, end == w, y + 1 == h];
        for (side, touch) in self.border_sides.iter_mut().zip(sides) {
            *side |= touch;
        }
        self.border_length += (sides[0] as usize + sides[2] as usize)
            + (sides[1] as usize + sides[3] as usize) * (end - x);
        self.border_pixels += if sides[1] || sides[3] {
            end - x
        } else {
            (sides[0] as usize + sides[2] as usize).min(end - x)
        };
        sides.contains(&true)
    }
}

// Mid-alpha away from the contour can indicate partially transparent core
// or milky background. Hair, glass and large feathers also produce this signal.
// Find the end of a run of edge-free neighborhoods, examining up to 32
// centers together. This avoids rechecking 49 neighbors at every sample of
// a uniformly translucent surface. The return value equals x on a crossing.
fn edge_free_end(a: &[f32], w: usize, h: usize, x: usize, y: usize, fg: bool) -> usize {
    let l = x.saturating_sub(RADIUS);
    let mut end = (x + RADIUS + 32).min(w);
    for row in y.saturating_sub(RADIUS)..(y + RADIUS + 1).min(h) {
        if let Some(at) = a[row * w + l..row * w + end]
            .iter()
            .position(|&v| core(v) != fg)
        {
            end = l + at;
            if end <= x + RADIUS {
                return x;
            }
        }
    }
    if end == w { w } else { end - RADIUS }
}

/// `min_pixels` is the inclusive upper bound for reporting small components
/// and enclosed holes. The core bbox uses [left, top, right, bottom) bounds.
pub fn spatial(a: &[f32], w: usize, h: usize, min_pixels: usize) -> Value {
    if w == 0 || h == 0 || w.checked_mul(h) != Some(a.len()) {
        return json!({"error":"invalid spatial plane dimensions"});
    }
    let mut frontier = Frontier::default();
    let mut extent = Extent::default();
    let (mut opaque, mut fractional, mut faint, mut translucent, mut invalid) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut residue, mut core_residue, mut interior_edges) = (0usize, 0usize, 0usize);
    let mut residue_samples = Vec::new();
    let (mut sum, mut softness) = (0f64, 0f64);
    for (y, row) in a.chunks_exact(w).enumerate() {
        let mut start = 0;
        let mut clear_until = 0;
        let mut fg = core(row[0]);
        let mut emit = |left: usize, right: usize, foreground: bool| {
            let border = if foreground {
                extent.record(left, right, y, w, h)
            } else {
                left == 0 || right == w || y == 0 || y + 1 == h
            };
            let label = frontier.labels.len();
            frontier.labels.push(Label {
                parent: label,
                next: usize::MAX,
                xy: [left, y],
                area: right - left,
                foreground,
                border,
            });
            frontier.row.push(Run { left, right, label });
        };
        for (x, &raw) in row.iter().enumerate() {
            let c = core(raw);
            if c != fg {
                emit(start, x, fg);
                fg = c;
                start = x;
                interior_edges += 1;
            }
            if y > 0 && c != core(a[(y - 1) * w + x]) {
                interior_edges += 1;
            }
            if raw == 0. {
                continue;
            }
            if raw == 1. {
                opaque += 1;
                continue;
            }
            invalid += usize::from(!(0.0..=1.0).contains(&raw));
            let v = normalized(raw);
            if v == 0. || v == 1. {
                opaque += v as usize;
                continue;
            }
            fractional += 1;
            sum += v as f64;
            if v <= 0.01 {
                faint += 1;
            }
            if v > 0.01 && v < 0.99 {
                translucent += 1;
                if clear_until <= x {
                    clear_until = edge_free_end(a, w, h, x, y, c);
                }
                if x < clear_until {
                    residue += 1;
                    core_residue += usize::from(c);
                    if residue_samples.len() < EXAMPLES {
                        residue_samples.push([x, y]);
                    }
                    continue;
                }
                // Integral of 6a(1-a) over a linear ramp of width d is d.
                // Only count 1–99% samples near the contour. A large area
                // of faint noise should not inflate this softness proxy.
                softness += 6. * v as f64 * (1. - v as f64);
            }
        }
        emit(start, w, fg);
        frontier.advance(min_pixels);
    }
    frontier.advance(min_pixels);
    let t = frontier.topology;
    let sides: Vec<_> = ["left", "top", "right", "bottom"]
        .into_iter()
        .zip(extent.border_sides)
        .filter_map(|(name, on)| on.then_some(name))
        .collect();
    json!({
        "area":sum+opaque as f64, "core_pixels":extent.pixels, "bbox":extent.bbox,
        "fractional_pixels":fractional,"faint_pixels":faint,"translucent_pixels":translucent,
        "invalid_pixels":invalid,"residue_pixels":residue,"core_residue_pixels":core_residue,
        "background_residue_pixels":residue-core_residue,"residue_samples":residue_samples,
        "components":t.components,"islands":t.islands,"island_samples":t.island_samples,
        "holes":t.holes,"pinholes":t.pinholes,"pinhole_samples":t.pinhole_samples,
        "border_pixels":extent.border_pixels,"border_sides":sides,
        "perimeter_px":interior_edges+extent.border_length,
        "softness_px":(interior_edges>0).then(||softness/interior_edges as f64)
    })
}

fn boundary(a: &[f32], i: usize, w: usize, border: bool) -> bool {
    core(a[i])
        && (border
            || [i - w, i, i + w]
                .into_iter()
                .any(|r| !core(a[r - 1]) || !core(a[r]) || !core(a[r + 1])))
}

fn iou(intersection: f64, union: f64) -> f64 {
    if union == 0. {
        1.
    } else {
        intersection / union
    }
}

/// Compare A to B. Soft areas are in equivalent opaque pixels. A threshold
/// boundary is a foreground pixel with any of its eight neighbors outside,
/// including out-of-frame neighbors. Two empty sets have IoU one.
pub fn compare(a: &[f32], b: &[f32], w: usize, h: usize) -> Value {
    if w == 0 || h == 0 || w.checked_mul(h) != Some(a.len()) || a.len() != b.len() {
        return json!({"error":"invalid comparison plane dimensions"});
    }
    let (mut overlap, mut extra, mut missing, mut squared, mut gradient) =
        (0f64, 0f64, 0f64, 0f64, 0f64);
    let (mut common, mut union, mut edge_common, mut edge_union) = (0usize, 0usize, 0usize, 0usize);
    let (mut excess, mut deficit) = ((0f64, None), (0f64, None));
    let mut above = vec![0f64; w];
    for y in 0..h {
        let mut left = 0f64;
        for (x, prev) in above.iter_mut().enumerate() {
            let i = y * w + x;
            let (u, v) = (normalized(a[i]) as f64, normalized(b[i]) as f64);
            overlap += u.min(v);
            let d = u - v;
            extra += d.max(0.);
            missing += (-d).max(0.);
            squared += d * d;
            if d > excess.0 {
                excess = (d, Some([x, y]));
            } else if -d > deficit.0 {
                deficit = (-d, Some([x, y]));
            }
            // Difference of the two alpha gradients equals the gradient of
            // the signed error. Average absolute one-pixel finite differences.
            if y > 0 {
                gradient += (d - *prev).abs();
            }
            if x > 0 {
                gradient += (d - left).abs();
            }
            *prev = d;
            left = d;
            if u >= 0.5 || v >= 0.5 {
                union += 1;
                common += usize::from(u >= 0.5 && v >= 0.5);
                let frame = x == 0 || y == 0 || x + 1 == w || y + 1 == h;
                let (p, q) = (boundary(a, i, w, frame), boundary(b, i, w, frame));
                edge_common += usize::from(p && q);
                edge_union += usize::from(p || q);
            }
        }
    }
    let n = a.len() as f64;
    let (largest, location) = if excess.0 >= deficit.0 {
        excess
    } else {
        deficit
    };
    let edges = ((w - 1) * h + (h - 1) * w).max(1);
    json!({
        "iou":iou(common as f64,union as f64),"soft_iou":iou(overlap,overlap+extra+missing),
        "boundary_iou":iou(edge_common as f64,edge_union as f64),
        "overlap_pixels":overlap,"extra_pixels":extra,"missing_pixels":missing,
        "extra_xy":excess.1,"missing_xy":deficit.1,
        "sad":extra+missing,"mae":(extra+missing)/n,"mse":squared/n,
        "gradient_mae":gradient/edges as f64,"max_error":largest,"worst_xy":location
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_with_diagonal_island_and_enclosed_pinhole() {
        let mut a = [0.; 8 * 5];
        for y in 1..=3 {
            a[8 * y + 1..8 * y + 4].fill(1.);
        }
        a[2 * 8 + 2] = 0.;
        a[6] = 0.5;
        a[8 + 7] = 0.5;
        let s = spatial(&a, 8, 5, 2);
        assert_eq!(s["area"], 9.);
        assert_eq!(s["core_pixels"], 10);
        assert_eq!(s["bbox"], json!([1, 0, 8, 4]));
        assert_eq!(s["components"], 2);
        assert_eq!(s["islands"], 1);
        assert_eq!(s["island_samples"], json!([{"xy":[6,0],"pixels":2}]));
        assert_eq!(s["holes"], 1);
        assert_eq!(s["pinholes"], 1);
        assert_eq!(s["pinhole_samples"], json!([{"xy":[2,2],"pixels":1}]));
        assert_eq!(s["border_pixels"], 2);
        assert_eq!(s["border_sides"], json!(["top", "right"]));
        assert_eq!(s["perimeter_px"], 24);
        assert_eq!(s["fractional_pixels"], 2);
        assert_eq!(s["translucent_pixels"], 2);
        assert_eq!(s["residue_pixels"], 0);
        assert_eq!(spatial(&a, 8, 5, 1)["islands"], 0);
        assert_eq!(spatial(&a, 8, 5, 0)["pinholes"], 0);
        // Connecting the black center through a slit to the border retires
        // the hole even though earlier rows had separate background labels.
        a[8 * 3 + 2] = 0.;
        assert_eq!(spatial(&a, 8, 5, 2)["holes"], 0);
    }

    #[test]
    fn row_merges_preserve_component_areas_and_bound_examples() {
        let mut a = vec![0.; 35 * 3];
        for x in (0..35).step_by(2) {
            a[x] = 1.;
        }
        a[35..70].fill(1.);
        let joined = spatial(&a, 35, 3, 53);
        assert_eq!(joined["components"], 1);
        assert_eq!(joined["island_samples"], json!([{"xy":[0,0],"pixels":53}]));
        let separate = spatial(&a[..35], 35, 1, 1);
        assert_eq!(separate["islands"], 18);
        assert_eq!(
            separate["island_samples"].as_array().unwrap().len(),
            EXAMPLES
        );
        assert_eq!(separate["border_pixels"], 18);
        assert_eq!(separate["perimeter_px"], 72);
    }

    #[test]
    fn residue_uses_clipped_neighborhood_and_ignores_near_endpoints() {
        let mut a = [0.35; 20 * 7];
        for row in a.chunks_exact_mut(20) {
            row[10..].fill(0.65);
        }
        let report = spatial(&a, 20, 7, 2);
        assert_eq!(report["core_residue_pixels"], 49);
        assert_eq!(report["background_residue_pixels"], 49);
        assert_eq!(report["residue_pixels"], 98);
        assert_eq!(report["residue_samples"][0], json!([0, 0]));
        let low = spatial(&[0.001, 0.01, 0.99, 0.999], 1, 4, 0);
        assert_eq!(low["translucent_pixels"], 0);
        assert_eq!(low["faint_pixels"], 2);
        assert_eq!(low["fractional_pixels"], 4);
        assert_eq!(low["border_pixels"], 2);
        let ramp = spatial(&[0., 0.5, 1.], 3, 1, 0);
        assert_eq!(ramp["softness_px"], 1.5);
        assert!(spatial(&[1.; 4], 2, 2, 0)["softness_px"].is_null());
    }

    #[test]
    fn invalid_inputs_keep_reports_finite() {
        for v in [spatial(&[], 0, 1, 4), compare(&[0.], &[], 1, 1)] {
            assert!(v["error"].is_string());
        }
        let a = [f32::NAN, -1., 2., f32::INFINITY];
        let s = spatial(&a, 2, 2, 0);
        assert_eq!(s["invalid_pixels"], 4);
        assert_eq!(s["area"], 1.);
        assert_eq!(s["core_pixels"], 1);
        assert_eq!(compare(&a, &[0., 0., 1., 0.], 2, 2)["sad"], 0.);
    }

    #[test]
    fn compare_measures_signed_soft_area_and_inner_contour_agreement() {
        let a = [0., 0.25, 1., 1.];
        let b = [0.5, 0.5, 1., 0.];
        let c = compare(&a, &b, 2, 2);
        assert_eq!(c["extra_pixels"], 1.);
        assert_eq!(c["missing_pixels"], 0.75);
        assert_eq!(c["overlap_pixels"], 1.25);
        assert_eq!(c["sad"], 1.75);
        assert_eq!(c["mae"], 1.75 / 4.);
        assert_eq!(c["mse"], 1.3125 / 4.);
        assert_eq!(c["iou"], 0.25);
        assert_eq!(c["soft_iou"], 1.25 / 3.);
        assert_eq!(c["worst_xy"], json!([1, 1]));
        assert_eq!(c["max_error"], 1.);
        assert_eq!(c["gradient_mae"], 0.75);
        assert_eq!(compare(&b, &a, 2, 2)["missing_pixels"], 1.);
        let mut hollow = [1.; 25];
        hollow[12] = 0.;
        let ring = compare(&[1.; 25], &hollow, 5, 5);
        assert_eq!(ring["iou"], 24. / 25.);
        assert_eq!(ring["boundary_iou"], 16. / 24.);
        let empty = compare(&[0.], &[0.], 1, 1);
        for key in ["iou", "soft_iou", "boundary_iou"] {
            assert_eq!(empty[key], 1.);
        }
        assert!(empty["worst_xy"].is_null());
        assert_eq!(empty["gradient_mae"], 0.);
    }
}
