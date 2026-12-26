//! Perspective-correct interpolants. The same point on the moving triangle
//! drives depth, shading, UVs and reprojection into a reference pose.
use super::{Camera, Mesh, Pose, Project, Triangle, V2, V3};
use anyhow::{Result, ensure};
use exr::prelude::{AnyChannel, AnyChannels, Encoding, FlatSamples, Image, WritableImage};
use serde_json::{Value, json};
use std::path::Path;

fn sub(a: V3, b: V3) -> V3 {
    std::array::from_fn(|i| a[i] - b[i])
}
fn cross([a, b, c]: V3, [d, e, f]: V3) -> V3 {
    [b * f - c * e, c * d - a * f, a * e - b * d]
}
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn normal(a: V3) -> V3 {
    let l = dot(a, a).sqrt();
    if l > 0. && l.is_finite() {
        a.map(|v| v / l)
    } else {
        [0., 0., -1.]
    }
}
fn interp<const D: usize>(verts: &[[f32; D]], [a, b, c]: Triangle, [l, m, r]: V3) -> [f32; D] {
    std::array::from_fn(|i| verts[a][i] * l + verts[b][i] * m + verts[c][i] * r)
}

fn normals(mesh: &Mesh, pose: &Pose) -> Vec<V3> {
    let mut result = vec![[0.; 3]; pose.vertices.len()];
    for &tri in &mesh.triangles {
        let [a, b, c] = tri.map(|i| pose.vertices[i]);
        let n = cross(sub(b, a), sub(c, a));
        for i in tri {
            for (dest, value) in result[i].iter_mut().zip(n) {
                *dest += value;
            }
        }
    }
    result.iter_mut().for_each(|n| *n = normal(*n));
    result
}

fn triangle([w, h]: [usize; 2], [a, b, c]: [V2; 3], mut emit: impl FnMut(usize, V3)) {
    let edge = |u: V2, v: V2, p: V2| (v[0] - u[0]) * (p[1] - u[1]) - (v[1] - u[1]) * (p[0] - u[0]);
    let area = edge(a, b, c);
    if area.abs() < 1e-8 {
        return;
    }
    let bounds = |i: usize, limit| {
        let start = a[i].min(b[i]).min(c[i]).floor() as usize;
        let end = a[i].max(b[i]).max(c[i]).ceil() as usize;
        start..end.min(limit)
    };
    for y in bounds(1, h) {
        for x in bounds(0, w) {
            let p = [x as f32 + 0.5, y as f32 + 0.5];
            let u = edge(b, c, p) / area;
            let v = edge(c, a, p) / area;
            let r = 1. - u - v;
            if u >= -1e-6 && v >= -1e-6 && r >= -1e-6 {
                let weights = [u.max(0.), v.max(0.), r.max(0.)];
                let sum = weights.iter().sum::<f32>();
                emit(y * w + x, weights.map(|n| n / sum));
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Hit {
    tri: u32,
    bc: V3,
    z: f32,
}
const NONE: u32 = u32::MAX;
const EMPTY: Hit = Hit {
    tri: NONE,
    bc: [0.; 3],
    z: f32::INFINITY,
};
struct View<'a> {
    pose: &'a Pose,
    triangles: &'a [Triangle],
    size: [usize; 2],
    hits: Vec<Hit>,
    mask: Option<Vec<f32>>,
}
impl<'a> View<'a> {
    fn new(
        mesh: &'a Mesh,
        pose: &'a Pose,
        project: &Project,
        channel: Option<&str>,
    ) -> Result<Self> {
        let size = [mesh.width as usize, mesh.height as usize];
        let mut hits = vec![EMPTY; size[0] * size[1]];
        let c = pose.camera;
        let points: Vec<_> = pose.vertices.iter().map(|&v| c.project(v)).collect();
        for (i, &tri) in mesh.triangles.iter().enumerate() {
            let depth = tri.map(|v| pose.vertices[v][2]);
            triangle(size, tri.map(|j| points[j]), |pixel, mut bc| {
                let z = if c.perspective() {
                    for k in 0..3 {
                        bc[k] /= depth[k];
                    }
                    let sum = bc.iter().sum::<f32>();
                    if sum <= 0. {
                        return;
                    }
                    bc = bc.map(|b| b / sum);
                    1. / sum
                } else {
                    dot(bc, depth)
                };
                if z < hits[pixel].z {
                    hits[pixel] = Hit {
                        tri: i as u32,
                        bc,
                        z,
                    };
                }
            });
        }
        let mask = channel
            .map(|name| -> Result<Vec<f32>> {
                let frame = crate::render::render(project, pose.frame as f64, 1, 0.)?;
                Ok(frame.plane(name)?.to_vec())
            })
            .transpose()?;
        Ok(Self {
            pose,
            triangles: &mesh.triangles,
            size,
            hits,
            mask,
        })
    }
    fn coverage(&self, index: usize) -> f32 {
        self.mask.as_ref().map_or(1., |a| a[index])
    }
    // Reference correspondence is invalid if the projected point is hidden.
    // Accept the same triangle or an adjacent surface within one pixel in Z.
    fn visible(&self, point: V3, face: usize) -> (V2, f32) {
        let c = self.pose.camera;
        let [x, y] = c.project(point);
        let [w, h] = self.size;
        if (c.perspective() && point[2] <= 0.)
            || !(0.0..w as f32).contains(&x)
            || !(0.0..h as f32).contains(&y)
        {
            return ([0.; 2], 0.);
        }
        let index = y as usize * w + x as usize;
        let hit = self.hits[index];
        let tolerance = if c.perspective() { point[2] } else { 1. } / c.fx.min(c.fy);
        // Depth alone can confuse two sides of a lip or a separate
        // foreground object. Only allow neighbors sharing mesh topology.
        let valid = hit.tri != NONE
            && (hit.tri == face as u32
                || ((point[2] - hit.z).abs() <= tolerance
                    && self.triangles[face]
                        .iter()
                        .any(|v| self.triangles[hit.tri as usize].contains(v))));
        if valid {
            ([x / w as f32, 1. - y / h as f32], self.coverage(index))
        } else {
            ([0.; 2], 0.)
        }
    }
}
fn exr<const N: usize>(
    path: &Path,
    [w, h]: [usize; 2],
    names: [&str; N],
    data: [Vec<f32>; N],
) -> Result<()> {
    let channels = names
        .into_iter()
        .zip(data)
        .map(|(name, data)| AnyChannel::new(name, FlatSamples::F32(data)))
        .collect();
    Image::from_encoded_channels(
        (w, h),
        Encoding::SMALL_LOSSLESS,
        AnyChannels::sort(channels),
    )
    .write()
    .to_file(path)?;
    Ok(())
}

fn inverse(path: &Path, mesh: &Mesh, view: &View, n: usize) -> Result<()> {
    let mut data: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.; n * n]);
    for (i, &tri) in mesh.uv_indices().iter().enumerate() {
        let pts = tri.map(|j| {
            let [u, v] = mesh.uv[j];
            [u * n as f32, (1. - v) * n as f32]
        });
        triangle([n, n], pts, |p, bc| {
            let point = interp(&view.pose.vertices, mesh.triangles[i], bc);
            let ([s, t], valid) = view.visible(point, i);
            if valid > data[3][p] {
                data[0][p] = s;
                data[1][p] = t;
                data[3][p] = valid;
            }
        });
    }
    exr(path, [n, n], ["R", "G", "B", "A"], data)
}

fn camera_normal(n: V3, c: Camera, point: V3) -> V3 {
    // Both windings are accepted. Orient the visible sheet toward the lens.
    let away = if c.perspective() { dot(n, point) } else { n[2] };
    let k = if away > 0. { -1. } else { 1. };
    [k * n[0], -k * n[1], -k * n[2]]
}

fn passes(path: &Path, mesh: &Mesh, view: &View, reference: &View) -> Result<(usize, usize)> {
    let p = view.pose;
    let normals = normals(mesh, p);
    let mut data: [Vec<f32>; 11] = std::array::from_fn(|_| vec![0.; view.hits.len()]);
    let mut count = 0;
    let mut tracked = 0;
    for (index, &hit) in view.hits.iter().enumerate() {
        if hit.tri == NONE {
            continue;
        }
        let alpha = view.coverage(index);
        if alpha <= 0. {
            continue;
        }
        count += 1;
        let i = hit.tri as usize;
        let tri = mesh.triangles[i];
        let bc = hit.bc;
        let pos = interp(&p.vertices, tri, bc);
        let n = normal(interp(&normals, tri, bc));
        let [x, y, z] = camera_normal(n, p.camera, pos);
        let target = interp(&reference.pose.vertices, tri, bc);
        let [u, v] = if mesh.projected_uv {
            mesh.st(reference.pose.camera.project(target))
        } else {
            interp(&mesh.uv, mesh.uv_indices()[i], bc)
        };
        let ([s, t], visible) = reference.visible(target, i);
        if visible > 0. {
            tracked += 1;
        }
        for (channel, value) in data
            .iter_mut()
            .zip([x, y, z, alpha, hit.z, u, v, alpha, s, t, visible])
        {
            channel[index] = value;
        }
    }
    exr(
        path,
        view.size,
        [
            "R", "G", "B", "A", "Z", "uv.R", "uv.G", "uv.B", "st.R", "st.G", "st.B",
        ],
        data,
    )?;
    Ok((count, tracked))
}

pub(super) fn write(
    dir: &Path,
    m: &Mesh,
    poses: &[Pose],
    reference: &Pose,
    p: &Project,
    channel: Option<&str>,
    atlas: Option<usize>,
) -> Result<Value> {
    let reference = View::new(m, reference, p, channel)?;
    let mut total = 0usize;
    let mut valid = 0usize;
    let mut empty = vec![];
    for pose in poses {
        let temporary;
        let view = if pose.frame == reference.pose.frame {
            &reference
        } else {
            temporary = View::new(m, pose, p, channel)?;
            &temporary
        };
        let (count, tracked) = passes(
            &dir.join(format!("surface.{:04}.exr", pose.frame)),
            m,
            view,
            &reference,
        )?;
        if let Some(n) = atlas {
            inverse(
                &dir.join(format!("unwrap.{:04}.exr", pose.frame)),
                m,
                view,
                n,
            )?;
        }
        if count == 0 {
            empty.push(pose.frame);
        }
        total += count;
        valid += tracked;
    }
    ensure!(total > 0, "no visible surface in the requested range");
    let mut info = json!({"source":"surface.####.exr","precision":"float32","visible_samples":total,
        "reference_visible_samples":valid,"empty_frames":empty.len(),"first_empty":empty.first(),
        "RGB":"unit normal, +X right, +Y up, +Z toward camera","A":"current coverage","Z":"original camera-space depth",
        "uv":"RG bottom-left UV, B current coverage","st":"RG reference plate lookup, B reference coverage, use min(A, st.B) for a shared soft edge"});
    if let Some(n) = atlas {
        info["atlas"] = json!({"source":"unwrap.####.exr","size":n,"RG":"current plate lookup","A":"visibility"});
    }
    Ok(info)
}
