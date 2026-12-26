//! Native host handoffs. Generated graphs contain no plate paths or callbacks.
//! Host identifiers must never interpolate arbitrary document text into Tcl.
use std::{
    fmt::Write as _,
    io::Write as _,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use tempfile::{NamedTempFile, TempDir};

use crate::{
    model::{Key, Mode, Project, Shape},
    render::render,
};

fn identifier(raw: &str) -> String {
    raw.chars()
        .take(64)
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

fn destination(project: &Project, path: &Path, extension: &str) -> Result<PathBuf> {
    project.validate()?;
    ensure!(
        path.extension()
            .is_some_and(|e| e.eq_ignore_ascii_case(extension)),
        "use a .{extension} destination"
    );
    ensure!(
        !path.try_exists()?,
        "destination exists: {}",
        path.display()
    );
    let parent = path.parent().context("missing output directory")?;
    std::fs::create_dir_all(parent)?;
    Ok(parent.join("."))
}

// Media stays private to this export and is cleaned up automatically on error.
// Publishing the script last prevents a client from seeing a half-baked shot.
fn publish(path: &Path, parent: &Path, body: &str, media: Option<TempDir>) -> Result<()> {
    let mut script = NamedTempFile::new_in(parent)?;
    script.write_all(body.as_bytes())?;
    script.persist_noclobber(path)?;
    if let Some(dir) = media {
        let _ = dir.keep();
    }
    Ok(())
}

fn media_directory(parent: &Path, path: &Path) -> Result<(TempDir, String)> {
    let name = identifier(
        &path
            .file_stem()
            .context("missing filename")?
            .to_string_lossy(),
    );
    let dir = tempfile::Builder::new()
        .prefix(&format!("{name}_mattes_"))
        .tempdir_in(parent)?;
    let relative = dir
        .path()
        .file_name()
        .context("missing media directory")?
        .to_string_lossy()
        .to_string();
    Ok((dir, relative))
}

/// Nuke's Roto curves use hexadecimal float32 bit patterns, including times.
fn number(n: f32) -> String {
    if n == 0.0 {
        "0".into()
    } else if n == 1.0 {
        "1".into()
    } else {
        format!("x{:08x}", n.to_bits())
    }
}

// The shared 'px' timeline encodes one list per coordinate. Set incoming and
// outgoing slopes separately so a corner between two linear motions survives.
fn axis(out: &mut String, times: &[i32], values: &[f32]) {
    out.push('{');
    if values.iter().all(|v| *v == values[0]) {
        write!(out, "{{{} -}}", number(values[0])).unwrap();
    } else {
        let slope = |i: usize| {
            let dt = f64::from(times[i + 1]) - f64::from(times[i]);
            ((f64::from(values[i + 1]) - f64::from(values[i])) / dt) as f32
        };
        for (i, &v) in values.iter().enumerate() {
            let left = if i == 0 { 0.0 } else { slope(i - 1) };
            let right = if i + 1 == values.len() { 0.0 } else { slope(i) };
            write!(
                out,
                "{{{} {} 1 {} 1}} ",
                number(v),
                number(left),
                number(right)
            )
            .unwrap();
        }
    }
    out.push('}');
}

fn knob(times: &[i32], values: &[f32]) -> String {
    if values.iter().all(|v| *v == values[0]) {
        return values[0].to_string();
    }
    let mut out = String::from("{{curve");
    for (frame, value) in times.iter().zip(values) {
        write!(out, " L x{frame} {value}").unwrap();
    }
    out.push_str("}}");
    out
}

fn vector(
    out: &mut String,
    project: &Project,
    shape: &Shape,
    index: usize,
    x: i64,
    y: i64,
) -> Result<()> {
    let mut times = Vec::new();
    let mut keys: Vec<&Key> = Vec::new();
    for (&frame, key) in &shape.keys {
        // Guard key at the last held integer frame.
        if let Some(&prev) = keys.last()
            && prev.hold
            && frame - 1 > *times.last().unwrap()
        {
            times.push(frame - 1);
            keys.push(prev);
        }
        times.push(frame);
        keys.push(key);
    }
    ensure!(
        times.iter().all(|t| t.unsigned_abs() <= 16_777_216),
        "Nuke curve time exceeds float32 precision"
    );
    let id = identifier(&shape.id);
    let pivot = format!(
        "{} {}",
        number(project.width as f32 * 0.5),
        number(project.height as f32 * 0.5)
    );
    let first = number(times[0] as f32);
    writeln!(
        out,
        "Roto {{\n inputs 0\n output alpha\n name RIF_shape_{index}_{id}\n xpos {x}\n ypos {y}"
    )?;
    out.push_str(" curves {{{v x3f99999a} {f 0} {n {layer Root {f 512} ");
    writeln!(
        out,
        "{{t {pivot}}} {{a}}\n    {{curvegroup S_{id} 576 bezier"
    )?;
    out.push_str("     {{cc {f 8192} {px ");
    if times.len() == 1 {
        out.push_str(&first);
    } else {
        out.push('{');
        for &t in &times {
            write!(out, "{} ", number(t as f32))?;
        }
        out.push('}');
    }

    let mut xs = Vec::with_capacity(keys.len());
    let mut ys = Vec::with_capacity(keys.len());
    for idx in 0..keys[0].points.len() {
        for part in 0..3 {
            xs.clear();
            ys.clear();
            for key in &keys {
                let v = &key.points[idx];
                // Points are absolute. Tangents are relative vectors.
                let [a, b] = match part {
                    0 => [v.i[0], -v.i[1]],
                    1 => [v.p[0], project.height as f32 - v.p[1]],
                    _ => [v.o[0], -v.o[1]],
                };
                xs.push(a);
                ys.push(b);
            }
            if keys.len() == 1 {
                write!(out, "\n       {{{} {}}}", number(xs[0]), number(ys[0]))?;
            } else {
                out.push_str("\n       {");
                axis(out, &times, &xs);
                out.push(' ');
                axis(out, &times, &ys);
                out.push('}');
            }
        }
    }
    out.push_str("}} idem}\n");
    write!(
        out,
        "     {{tx {first} {pivot}}} {{a str 1 sb 1 tt x40800000}}"
    )?;
    out.push_str("}}}}}\n}\n");

    let sizes: Vec<_> = keys.iter().map(|k| k.feather).collect();
    if sizes.iter().any(|&v| v > 0.0) {
        writeln!(
            out,
            "Blur {{\n channels alpha\n size {}\n xpos {x}\n ypos {}\n}}",
            knob(&times, &sizes),
            y + 45
        )?;
    }
    let opacity: Vec<_> = keys.iter().map(|k| k.opacity).collect();
    if opacity.iter().any(|&v| v != 1.0) {
        writeln!(
            out,
            "Grade {{\n channels alpha\n multiply {}\n xpos {x}\n ypos {}\n}}",
            knob(&times, &opacity),
            y + 90
        )?;
    }
    Ok(())
}

fn merge(out: &mut String, mode: &Mode, x: i64, y: i64, first: i32, last: i32) -> Result<()> {
    let operation = match mode {
        Mode::Add => "over",
        Mode::Subtract => "stencil",
        Mode::Intersect => "mask",
        Mode::Xor => "xor",
    };
    // Top of the Nuke stack is input 0 (B). Bypass the whole merge outside
    // the layer lifetime: merging a transparent A would erase B for 'mask'.
    writeln!(
        out,
        "push $rif_base\nMerge2 {{\n inputs 2\n operation {operation}\n disable {{{{frame<{first}||frame>{last}}}}}\n xpos {x}\n ypos {y}\n}}"
    )?;
    Ok(())
}

pub fn nuke(project: &Project, path: &Path) -> Result<()> {
    let parent = destination(project, path, "nk")?;
    let mut media = None;
    let (first, last, w, h) = (project.first, project.last, project.width, project.height);
    let mut out = format!(
        "version 15.0 v1\nRoot {{\n inputs 0\n first_frame {first}\n last_frame {last}\n fps {}\n format \"{w} {h} 0 0 {w} {h} 1 RIF_{w}x{h}\"\n}}\n",
        project.fps
    );
    let channels = project.channels();
    let mut bottom = 0;
    for (ci, channel) in channels.iter().enumerate() {
        let x = ci as i64 * 390;
        let mut y = 60;
        writeln!(
            out,
            "Constant {{\n inputs 0\n color {{0 0 0 0}}\n xpos {x}\n ypos 0\n}}"
        )?;
        for (index, raster) in project
            .rasters
            .iter()
            .enumerate()
            .filter(|(_, r)| r.enabled && &r.channel == channel)
        {
            let (start, end) = (raster.first.max(first), raster.last.min(last));
            if start > end {
                continue;
            }
            if media.is_none() {
                media = Some(media_directory(&parent, path)?);
            }
            let (dir, folder) = media.as_ref().unwrap();
            let mut plane = raster.clone();
            plane.mode = Mode::Add;
            let single = Project {
                shapes: vec![],
                rasters: vec![plane],
                ..project.clone()
            };
            for frame in start..=end {
                let exr = dir.path().join(format!("mask_{index}.{frame:04}.exr"));
                render(&single, f64::from(frame), 1, 0.0)?.exr_channel(&exr, "alpha")?;
            }
            writeln!(
                out,
                "set rif_base [stack 0]\nRead {{\n inputs 0\n name RIF_mask_{index}_{}\n file \"[file dirname [value root.name]]/{folder}/mask_{index}.%04d.exr\"\n raw true\n first {start}\n last {end}\n origfirst {start}\n origlast {end}\n xpos {}\n ypos {y}\n}}",
                identifier(&raster.id),
                x - 170
            )?;
            merge(&mut out, &raster.mode, x, y + 50, start, end)?;
            y += 130;
        }
        for (index, shape) in project
            .shapes
            .iter()
            .enumerate()
            .filter(|(_, s)| s.enabled && &s.channel == channel)
        {
            out.push_str("set rif_base [stack 0]\n");
            vector(&mut out, project, shape, index, x - 170, y)?;
            merge(
                &mut out,
                &shape.mode,
                x,
                y + 90,
                shape.start.unwrap_or(first),
                shape.end.unwrap_or(last),
            )?;
            y += 160;
        }
        writeln!(
            out,
            "NoOp {{\n name RIF_split_{ci}_{}\n xpos {x}\n ypos {y}\n}}\nset rif_split_{ci} [stack 0]",
            identifier(channel)
        )?;
        bottom = bottom.max(y);
    }
    let x = channels.len() as i64 * 390;
    writeln!(
        out,
        "Constant {{\n inputs 0\n color {{0 0 0 0}}\n xpos {x}\n ypos {bottom}\n}}"
    )?;
    for ci in 0..channels.len() {
        bottom += 50;
        writeln!(out, "set rif_base [stack 0]\npush $rif_split_{ci}")?;
        merge(&mut out, &Mode::Add, x, bottom, first, last)?;
    }
    writeln!(
        out,
        "NoOp {{\n name RIF_alpha\n xpos {x}\n ypos {}\n}}",
        bottom + 60
    )?;
    publish(path, &parent, &out, media.map(|(dir, _)| dir))
}

pub fn flame(
    project: &Project,
    path: &Path,
    samples: u32,
    shutter: f64,
) -> Result<serde_json::Value> {
    let parent = destination(project, path, "py")?;
    ensure!(
        !path.with_extension("batch").try_exists()?,
        "Batch setup already exists"
    );
    let (dir, folder) = media_directory(&parent, path)?;
    let mut channels = vec!["alpha".to_string()];
    channels.extend(project.channels());
    let names: Vec<_> = channels
        .iter()
        .enumerate()
        .map(|(i, c)| format!("M{i}_{}", identifier(c)))
        .collect();
    let mut masks = Vec::new();
    let mut reports = Vec::new();
    for (channel, name) in channels.iter().zip(&names).skip(1) {
        if project
            .shapes
            .iter()
            .any(|s| s.enabled && &s.channel == channel)
        {
            let setup = dir.path().join(format!("{name}.mask"));
            let report = crate::gmask::export(project, &setup, Some(channel))?;
            reports.push(serde_json::json!({"channel":channel, "path":setup,"gmask":report}));
            masks.push(name);
        }
    }
    for (index, frame) in (project.first..=project.last).enumerate() {
        let matte = render(project, f64::from(frame), samples, shutter)?;
        for (name, channel) in names.iter().zip(&channels) {
            matte.exr_channel(
                &dir.path().join(format!("{name}.{:06}.exr", index + 1)),
                channel,
            )?;
        }
    }
    let body = format!(
        "# Generated by rotoisfun. Run inside Flame with runpy.run_path().\nFOLDER = {}\nNAMES = {}\nMASKS = {}\nFIRST = {}\nCOUNT = {}\n{}",
        serde_json::to_string(&folder)?,
        serde_json::to_string(&names)?,
        serde_json::to_string(&masks)?,
        project.first,
        i64::from(project.last) - i64::from(project.first) + 1,
        include_str!("../hosts/flame_batch.py")
    );
    publish(path, &parent, &body, Some(dir))?;
    Ok(serde_json::json!({"media_directory":parent.join(folder),"tracers":reports}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn example() -> Project {
        serde_json::from_value(json!({
            "version":1,"revision":0,"width":16,"height":16,"first":1,"last":3,"fps":24,
            "shapes":[
                {"id":"arm [bad] $var }", "channel":"arm", "keys":{
                    "1":{"points":[{"p":[1,2],"i":[-2,3],"o":[3,-2]},{"p":[13,3]},{"p":[1,14]}], "hold":true},
                    "3":{"points":[{"p":[7,8]},{"p":[13,9]},{"p":[7,15]}],"opacity":0.5,"feather":2}
                }},
                {"id":"cut","mode":"subtract","channel":"arm","start":2,
                    "keys":{"1":{"points":[{"p":[2,1]},{"p":[3,1]},{"p":[2,3]}]}}}
            ]
        })).unwrap()
    }

    #[test]
    fn native_curves_hold_handles_and_lifetime() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("shot.nk");
        nuke(&example(), &path)?;
        let text = std::fs::read_to_string(&path)?;
        assert_eq!(text.matches('{').count(), text.matches('}').count());
        assert_eq!(text.matches("curvegroup").count(), 2);
        // Times 1, 2 (last held frame), 3. Y handles flip without a translation.
        assert!(text.contains("{px {1 x40000000 x40400000 "));
        assert!(text.contains("{xc0400000 0 1 0 1}"));
        assert!(text.contains("{x41600000 0 1 0 1}"));
        assert!(text.contains("operation stencil\n disable {{frame<2||frame>3}}"));
        assert!(text.contains("multiply {{curve L x1 1 L x2 1 L x3 0.5}}"));
        assert!(!text.contains("[bad]") && !text.contains("$var"));
        assert_eq!(std::fs::read_dir(temp.path())?.count(), 1);
        assert!(nuke(&example(), &path).is_err());
        Ok(())
    }

    #[test]
    fn flame_has_online_combined_and_split_media() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("shot.py");
        flame(&example(), &path, 4, 0.5)?;
        let body = std::fs::read_to_string(&path)?;
        let media = std::fs::read_dir(temp.path())?
            .flatten()
            .find(|f| f.path().is_dir())
            .unwrap();
        assert!(body.contains(media.file_name().to_str().unwrap()));
        assert_eq!(std::fs::read_dir(media.path())?.count(), 7);
        assert!(body.contains(r#"MASKS = ["M1_arm"]"#));
        let mask = std::fs::read_to_string(media.path().join("M1_arm.mask"))?;
        assert_eq!(mask.matches("Node GMask").count(), 2);
        for id in ["M0_alpha", "M1_arm"] {
            let frame = media.path().join(format!("{id}.000001.exr"));
            let img = image::open(frame)?.into_rgba32f();
            assert!(img.get_pixel(4, 5)[3] > 0.9);
            assert_eq!(img.get_pixel(15, 15)[3], 0.0);
        }
        assert!(flame(&example(), &path, 4, 0.5).is_err());
        Ok(())
    }

    #[test]
    fn nuke_bakes_raster_before_splines_and_cleans_failed_bakes() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let input = temp.path().join("input.png");
        let path = temp.path().join("mixed.nk");
        let mut p = example();
        p.rasters.push(serde_json::from_value(json!({
            "id":"soft", "channel":"arm","component":"alpha","source": input,
            "first":1, "last":1, "mode":"intersect"
        }))?);
        assert!(nuke(&p, &path).is_err());
        assert_eq!(std::fs::read_dir(temp.path())?.count(), 0);
        image::RgbaImage::from_pixel(16, 16, image::Rgba([255, 255, 255, 64])).save(&input)?;
        nuke(&p, &path)?;
        let text = std::fs::read_to_string(&path)?;
        assert!(text.find("operation mask").unwrap() < text.find("curvegroup").unwrap());
        let media = std::fs::read_dir(temp.path())?
            .flatten()
            .find(|f| f.path().is_dir())
            .unwrap();
        let image = image::open(media.path().join("mask_0.0001.exr"))?.into_rgba32f();
        assert!((image.get_pixel(0, 0)[3] - 64.0 / 255.0).abs() < 0.001);
        Ok(())
    }
}
