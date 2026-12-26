use crate::{
    api::Assist,
    media,
    model::{Mode, Project, Raster},
    store,
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    process::{Command, Stdio},
    sync::OnceLock,
};

enum Helper {
    Executable(PathBuf),
    Backend(Box<crate::backends::Profile>),
}
static HELPERS: OnceLock<BTreeMap<String, Helper>> = OnceLock::new();
pub fn register(entries: Vec<String>, backends: Option<PathBuf>) -> Result<()> {
    let mut map = BTreeMap::new();
    for entry in entries {
        let (name, path) = entry
            .split_once('=')
            .context("helper must be NAME=EXECUTABLE")?;
        ensure!(
            !matches!(name, "chroma" | "guided" | "sample_key")
                && !name.is_empty()
                && !map.contains_key(name),
            "reserved or duplicate helper"
        );
        let path = PathBuf::from(path).canonicalize()?;
        ensure!(path.is_file(), "helper must be an executable file");
        map.insert(name.into(), Helper::Executable(path));
    }
    if let Some(path) = backends {
        for (name, profile) in crate::backends::load(&path)? {
            ensure!(
                !matches!(name.as_str(), "chroma" | "guided" | "sample_key")
                    && !map.contains_key(&name),
                "reserved or duplicate helper {name}"
            );
            map.insert(name, Helper::Backend(Box::new(profile)));
        }
    }
    assert!(HELPERS.set(map).is_ok(), "register once");
    Ok(())
}
pub fn list() -> Value {
    let mut result: Value = serde_json::from_str(include_str!("../models.json")).unwrap();
    result["available"] = json!(
        ["chroma", "guided", "sample_key"]
            .into_iter()
            .chain(
                HELPERS
                    .get()
                    .into_iter()
                    .flat_map(|m| m.keys().map(String::as_str))
            )
            .collect::<Vec<_>>()
    );
    let backends: BTreeMap<_, _> = HELPERS
        .get()
        .into_iter()
        .flatten()
        .filter_map(|(name, helper)| match helper {
            Helper::Backend(profile) => Some((name, profile.describe())),
            Helper::Executable(_) => None,
        })
        .collect();
    result["backends"] = json!(backends);
    result["surface_solvers"] = json!(crate::surface::available());
    result
}
#[derive(Deserialize)]
struct Output {
    source: String,
    component: String,
}

pub fn assist(p: &mut Project, a: &Assist) -> Result<tempfile::TempDir> {
    ensure!(p.source.is_some(), "helper needs a plate");
    ensure!(
        a.helper != "corridorkey2"
            || a.options["linear"] != true
            || store::plate_manifest(p.source.as_deref()).is_none(),
        "managed model plate is display-ready. Remove CorridorKey linear"
    );
    ensure!(
        a.options.is_object() || a.options.is_null(),
        "expected JSON object options"
    );
    let opts = if a.options.is_null() {
        json!({})
    } else {
        a.options.clone()
    };
    let dir = store::resolve(&a.project)?
        .parent()
        .unwrap()
        .join(".rotoisfun");
    let dir = store::resolve(&dir)?;
    std::fs::create_dir_all(&dir)?;
    let dest = tempfile::Builder::new().prefix("matte-").tempdir_in(&dir)?;
    let output = dest.path().canonicalize()?;
    let result = if a.helper == "guided" {
        crate::guided::run(p, opts, &output)?;
        Output {
            source: output.join("alpha.####.png").to_string_lossy().to_string(),
            component: "luma".into(),
        }
    } else if a.helper == "sample_key" {
        crate::sample_key::run(p, opts, &output)?;
        Output {
            source: output.join("alpha.####.png").to_string_lossy().to_string(),
            component: "luma".into(),
        }
    } else if a.helper == "chroma" {
        let screen = opts
            .get("screen")
            .and_then(Value::as_str)
            .unwrap_or("green");
        let low = opts.get("low").and_then(Value::as_f64).unwrap_or(0.03);
        let high = opts.get("high").and_then(Value::as_f64).unwrap_or(0.38);
        ensure!(
            matches!(screen, "green" | "blue") && 0. <= low && low < high && high <= 1.,
            "screen green or blue, 0 <= low < high <= 1"
        );
        for f in p.first..=p.last {
            let plate = media::plate(p, f)?;
            let mask = image::ImageBuffer::from_fn(p.width, p.height, |x, y| {
                let [r, g, b] = plate.get_pixel(x, y).0;
                let (s, c) = if screen == "blue" {
                    (b, r.max(g))
                } else {
                    (g, r.max(b))
                };
                let d = (s as f64 - c as f64) / 255.;
                let t = ((d - low) / (high - low)).clamp(0., 1.);
                image::Luma([((1. - t * t * (3. - 2. * t)) * 65535.).round() as u16])
            });
            mask.save(output.join(format!("alpha.{f:04}.png")))?;
        }
        Output {
            source: output.join("alpha.####.png").to_string_lossy().to_string(),
            component: "luma".into(),
        }
    } else {
        let helper = HELPERS.get().and_then(|m| m.get(&a.helper)).context(
            "unknown helper, use --register NAME=EXECUTABLE or --backends FILE at startup",
        )?;
        let exe = match helper {
            Helper::Executable(exe) => exe,
            Helper::Backend(profile) => {
                let r = Raster {
                    id: a.id.clone(),
                    channel: a.channel.clone(),
                    source: output.join("alpha.####.png").to_string_lossy().to_string(),
                    component: profile.component().into(),
                    mode: Mode::Add,
                    enabled: true,
                    first: p.first,
                    last: p.last,
                };
                // Validate the requested ID and channel before submitting paid work.
                p.rasters.push(r);
                p.validate()?;
                profile.run(p, p.rasters.last().unwrap(), &opts)?;
                return Ok(dest);
            }
        };
        let mut cmd = Command::new(exe);
        if let Some(root) = store::root() {
            cmd.env("ROTOISFUN_ROOT", root);
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .context("starting helper")?;
        let sent = serde_json::to_writer(
            child.stdin.take().unwrap(),
            &json!({"project":p,"options":opts,"output":output}),
        );
        let out = child.wait_with_output()?;
        ensure!(out.status.success(), "{} failed ({})", a.helper, out.status);
        sent?;
        serde_json::from_slice::<Output>(&out.stdout)
            .context("expected one helper JSON response")?
    };
    let r = Raster {
        id: a.id.clone(),
        channel: a.channel.clone(),
        source: result.source,
        component: result.component,
        mode: Mode::Add,
        enabled: true,
        first: p.first,
        last: p.last,
    };
    for f in p.first..=p.last {
        let path = media::pattern(&r.source, f)?;
        ensure!(
            path.canonicalize()?.starts_with(&output),
            "helper output must be inside assigned directory"
        );
        media::mask(p, &r, f)?;
    }
    p.rasters.push(r);
    p.validate()?;
    Ok(dest)
}
