//! USD uses +Y up, camera looking down -Z. Film apertures and focal length
//! are in tenths of a scene unit. The original filmback is unknowable from
//! intrinsics, so preserve the projection, not a purported lens in mm.
use super::{Camera, Mesh, Pose, V3};
use anyhow::Result;
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

fn point([x, y, z]: V3, offset: f32) -> V3 {
    [x, -y, -z - offset]
}

fn film(c: Camera, w: f32, h: f32, film_width: f32) -> [f32; 5] {
    let f = if c.perspective() {
        film_width * c.fx / w
    } else {
        10.
    };
    let (a, b) = (f / c.fx, f / c.fy);
    [w * a, h * b, (0.5 * w - c.cx) * a, (c.cy - 0.5 * h) * b, f]
}

fn obj(path: &Path, mesh: &Mesh, pose: &Pose, offset: f32) -> Result<()> {
    let mut file = BufWriter::new(File::create(
        path.join(format!("mesh.{:04}.obj", pose.frame)),
    )?);
    writeln!(file, "# rotoisfun camera coordinates, +Y up, -Z forward")?;
    for &v in &pose.vertices {
        let [x, y, z] = point(v, offset);
        writeln!(file, "v {x} {y} {z}")?;
    }
    for [s, t] in &mesh.uv {
        writeln!(file, "vt {s} {t}")?;
    }
    for (tri, tex) in mesh.triangles.iter().zip(mesh.uv_indices()) {
        write!(file, "f")?;
        for (i, u) in tri.iter().zip(tex) {
            write!(file, " {}/{}", i + 1, u + 1)?;
        }
        writeln!(file)?;
    }
    file.flush()?;
    Ok(())
}

pub(super) fn write(dir: &Path, m: &Mesh, poses: &[Pose], fps: f64, objs: bool) -> Result<Value> {
    let w = m.width as f32;
    let h = m.height as f32;
    let perspective = poses[0].camera.perspective();
    let (lo, hi) = poses
        .iter()
        .flat_map(|p| &p.vertices)
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), v| {
            (a.min(v[2]), b.max(v[2]))
        });
    // Relative-depth fits can straddle z=0. One constant push keeps the
    // whole animated mesh in front of the orthographic camera.
    let offset = if perspective { 0. } else { (1. - lo).max(0.) };
    let near = (lo + offset) * 0.5;
    let far = (hi + offset) * 2.;
    let coords = json!({"input":"x right, y down, +z forward","export":"x right, y up, -z forward",
        "export_z_offset":offset,"point_transform":"[x,-y,-z-export_z_offset]",
        "lens":"pinhole or orthographic fit in pixel units, no distortion or world solve"});
    let cameras: Vec<_> = poses
        .iter()
        .map(|p| json!({"frame":p.frame,"camera":p.camera}))
        .collect();
    fs::write(
        dir.join("camera.json"),
        serde_json::to_vec_pretty(&json!({
            "width":m.width,"height":m.height,"fps":fps,"provider":m.provider,"metadata":m.metadata,
            "coordinates":coords,"clip":[near,far],"frames":cameras
        }))?,
    )?;
    let projection = if perspective {
        "perspective"
    } else {
        "orthographic"
    };
    // Metric head fits use one stage unit per metre. Proxy depth and
    // custom meshes have arbitrary scale unless the solver declares it.
    let metres = m
        .metadata
        .as_ref()
        .and_then(|v| v.get("units"))
        .and_then(Value::as_str)
        == Some("metres");
    let unit_metadata = if metres {
        "    metersPerUnit = 1\n"
    } else {
        ""
    };
    let film_width = if metres { 0.36 } else { 36. };
    let start = poses[0].frame;
    let end = poses.last().unwrap().frame;
    let mut file = BufWriter::new(File::create(dir.join("surface.usda"))?);
    writeln!(
        file,
        r#"#usda 1.0
(
    defaultPrim = "Surface"
    upAxis = "Y"
{unit_metadata}    startTimeCode = {start}
    endTimeCode = {end}
    framesPerSecond = {fps}
    timeCodesPerSecond = {fps}
)
def Xform "Surface"
{{
    def Camera "Camera"
    {{
        token projection = "{projection}"
        float2 clippingRange = ({near}, {far})"#
    )?;
    for (index, name) in [
        "horizontalAperture",
        "verticalAperture",
        "horizontalApertureOffset",
        "verticalApertureOffset",
        "focalLength",
    ]
    .iter()
    .enumerate()
    {
        writeln!(file, "        float {name}.timeSamples = {{")?;
        for p in poses {
            writeln!(
                file,
                "            {}: {},",
                p.frame,
                film(p.camera, w, h, film_width)[index]
            )?;
        }
        writeln!(file, "        }}")?;
    }
    writeln!(
        file,
        r#"    }}
    def Mesh "Head"
    {{
        uniform token subdivisionScheme = "none"
        uniform bool doubleSided = true"#
    )?;
    writeln!(
        file,
        "        int[] faceVertexCounts = {:?}",
        vec![3; m.triangles.len()]
    )?;
    writeln!(
        file,
        "        int[] faceVertexIndices = {:?}",
        m.triangles.as_flattened()
    )?;
    write!(file, "        texCoord2f[] primvars:st = [")?;
    for (i, [u, v]) in m.uv.iter().enumerate() {
        if i != 0 {
            write!(file, ", ")?;
        }
        write!(file, "({u}, {v})")?;
    }
    writeln!(file, "] (interpolation = \"faceVarying\")")?;
    writeln!(
        file,
        "        int[] primvars:st:indices = {:?}",
        m.uv_indices().as_flattened()
    )?;
    writeln!(file, "        point3f[] points.timeSamples = {{")?;
    for pose in poses {
        if objs {
            obj(dir, m, pose, offset)?;
        }
        write!(file, "            {}: [", pose.frame)?;
        for (i, &p) in pose.vertices.iter().enumerate() {
            let [x, y, z] = point(p, offset);
            if i != 0 {
                write!(file, ", ")?;
            }
            write!(file, "({x}, {y}, {z})")?;
        }
        writeln!(file, "],")?;
    }
    writeln!(file, "        }}\n    }}\n}}")?;
    file.flush()?;
    Ok(coords)
}
