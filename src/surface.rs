//! Frame-indexed mesh interchange. Camera input uses OpenCV axes, while
//! exported normals and USD geometry use +Y up, camera looking down -Z.
mod geometry;
mod raster;
use crate::{api::Run, model::Project, store};
use anyhow::{Context, Result, ensure};
use clap::Args;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::OnceLock,
};

static SOLVERS: OnceLock<BTreeMap<String, PathBuf>> = OnceLock::new();
pub fn register(entries: Vec<String>) -> Result<()> {
    let mut map = BTreeMap::new();
    for entry in entries {
        let (name, exe) = entry
            .split_once('=')
            .context("use --surface-solver NAME=EXECUTABLE")?;
        ensure!(
            !name.is_empty()
                && name.len() <= 128
                && name
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
                && !map.contains_key(name),
            "invalid or duplicate surface solver name"
        );
        let file = Path::new(exe).canonicalize()?;
        ensure!(file.is_file(), "surface solver must be an executable file");
        map.insert(name.to_owned(), file);
    }
    ensure!(
        SOLVERS.set(map).is_ok(),
        "already registered surface solvers"
    );
    Ok(())
}
pub fn available() -> Vec<&'static String> {
    SOLVERS.get().into_iter().flat_map(|m| m.keys()).collect()
}

#[derive(Args, Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Surface {
    project: PathBuf,
    /// Local frame-indexed camera mesh JSON. Supply either mesh or solver.
    #[arg(long)]
    mesh: Option<PathBuf>,
    /// Trusted executable registered at startup. See models.surface_solvers.
    #[arg(long)]
    solver: Option<String>,
    /// New directory for OpenEXR passes, USD scene and camera metadata.
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    first: Option<i32>,
    #[arg(long)]
    last: Option<i32>,
    /// Reference plate frame for the projected ST map. Defaults to first.
    #[arg(long)]
    reference: Option<i32>,
    /// Matte gating the visible surface, for example skin.
    #[arg(long)]
    channel: Option<String>,
    /// Write inverse UV-to-plate maps at this square resolution (64..4096).
    #[arg(long)]
    atlas: Option<usize>,
    /// Also write numbered Wavefront OBJ files.
    #[arg(long)]
    #[serde(default)]
    obj: bool,
    /// Geometry and camera only, skip EXRs.
    #[arg(long)]
    #[serde(default)]
    no_maps: bool,
}
type V3 = [f32; 3];
type V2 = [f32; 2];
type Triangle = [usize; 3];

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Projection {
    Perspective,
    Orthographic,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Camera {
    projection: Projection,
    fx: f32,
    fy: f32,
    cx: f32,
    cy: f32,
}
impl Camera {
    fn perspective(self) -> bool {
        self.projection == Projection::Perspective
    }
    fn project(self, [x, y, z]: V3) -> V2 {
        let d = if self.perspective() { z } else { 1. };
        [self.fx * (x / d) + self.cx, self.fy * (y / d) + self.cy]
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pose {
    frame: i32,
    camera: Camera,
    vertices: Vec<V3>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Mesh {
    version: u32,
    width: u32,
    height: u32,
    provider: String,
    triangles: Vec<Triangle>,
    #[serde(default)]
    uv: Vec<V2>,
    uv_triangles: Option<Vec<Triangle>>,
    frames: Vec<Pose>,
    metadata: Option<Value>,
    #[serde(skip)]
    projected_uv: bool,
}

impl Mesh {
    fn pose(&self, n: i32) -> Result<&Pose> {
        self.frames
            .binary_search_by_key(&n, |p| p.frame)
            .map(|i| &self.frames[i])
            .ok()
            .with_context(|| format!("no solved mesh for frame {n}"))
    }
    fn validate(&self, p: &Project) -> Result<()> {
        ensure!(
            self.version == 1 && self.width == p.width && self.height == p.height,
            "mesh version or plate size mismatch"
        );
        ensure!(
            !self.provider.is_empty() && self.provider.len() <= 128,
            "missing or invalid provider"
        );
        if let Some(fps) = self.metadata.as_ref().and_then(|m| m.get("fps")) {
            ensure!(
                fps.as_f64().is_some_and(|fps| (fps - p.fps).abs() < 0.001),
                "mesh frame rate differs from project"
            );
        }
        let first = self.frames.first().context("missing mesh frames")?;
        let count = first.vertices.len();
        ensure!(
            (3..=1_000_000).contains(&count) && (1..=2_000_000).contains(&self.triangles.len()),
            "invalid mesh size"
        );
        ensure!(
            self.triangles.iter().all(|&[a, b, c]| a < count
                && b < count
                && c < count
                && a != b
                && b != c
                && a != c),
            "invalid vertex index or repeated vertex"
        );
        ensure!(
            self.frames
                .windows(2)
                .all(|s| s[1].frame.checked_sub(s[0].frame) == Some(1)),
            "expected consecutive, ordered mesh frames"
        );
        for pose in &self.frames {
            let c = pose.camera;
            ensure!(
                pose.vertices.len() == count,
                "changing topology at frame {}",
                pose.frame
            );
            ensure!(
                c.projection == first.camera.projection
                    && c.fx > 1e-6
                    && c.fy > 1e-6
                    && [c.fx, c.fy, c.cx, c.cy].iter().all(|v| v.abs() < 1e9),
                "invalid or varying projection model"
            );
            ensure!(
                pose.vertices
                    .iter()
                    .all(|&v| v.iter().all(|t| t.abs() < 1e9)
                        && (!c.perspective() || v[2] > 1e-6)
                        && c.project(v).iter().all(|t| t.abs() < 1e8)),
                "invalid point or point behind camera at frame {}",
                pose.frame
            );
        }
        ensure!(
            self.uv
                .iter()
                .flatten()
                .all(|t| (-1e-5..=1.00001).contains(t)),
            "UV coordinates must be in tile [0,1]"
        );
        if let Some(idx) = &self.uv_triangles {
            ensure!(
                idx.len() == self.triangles.len()
                    && idx.iter().flatten().all(|&i| i < self.uv.len()),
                "invalid UV triangles"
            );
        } else {
            ensure!(
                self.uv.is_empty() || self.uv.len() == count,
                "expected one UV per vertex or explicit uv_triangles"
            );
        }
        Ok(())
    }
    fn uv_indices(&self) -> &[Triangle] {
        self.uv_triangles.as_deref().unwrap_or(&self.triangles)
    }
    fn st(&self, [x, y]: V2) -> V2 {
        [x / self.width as f32, 1. - y / self.height as f32]
    }
}

impl Surface {
    fn read_mesh(&self, p: &Project, dir: &Path, last: i32) -> Result<Mesh> {
        let path = match (&self.mesh, &self.solver) {
            (Some(path), None) => store::resolve(path)?,
            (None, Some(name)) => {
                let exe = SOLVERS
                    .get()
                    .and_then(|s| s.get(name))
                    .context("unknown solver, check models.surface_solvers")?;
                let src = p
                    .source
                    .as_deref()
                    .context("solver requires a linked plate")?;
                // A video starts at p.first even if the requested export is a subrange.
                // Disallow a symlink escape inside a numbered plate before dispatch.
                for n in p.first..=last {
                    ensure!(
                        crate::media::pattern(src, n)?.is_file(),
                        "missing input at frame {n}"
                    );
                }
                let file = dir.join("mesh.json");
                let mut cmd = Command::new(exe);
                if let Some(root) = store::root() {
                    cmd.env("ROTOISFUN_ROOT", root);
                }
                let result = cmd
                    .arg("--input")
                    .arg(src)
                    .arg("--output")
                    .arg(&file)
                    .arg("--first")
                    .arg(p.first.to_string())
                    .arg("--last")
                    .arg(last.to_string())
                    .arg("--fps")
                    .arg(p.fps.to_string())
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::inherit())
                    .status()
                    .context("starting surface solver")?;
                ensure!(result.success(), "{name} failed ({result})");
                ensure!(!file.is_symlink(), "unexpected solver symlink");
                store::resolve(&file)?
            }
            _ => anyhow::bail!("choose exactly one of mesh and solver"),
        };
        let meta = path.metadata()?;
        ensure!(
            meta.is_file() && meta.len() <= 512 << 20,
            "expected mesh JSON up to 512 MiB, split long shots"
        );
        let mesh: Mesh =
            serde_json::from_slice(&fs::read(&path)?).context("reading surface JSON")?;
        mesh.validate(p)?;
        Ok(mesh)
    }
}

impl Run for Surface {
    fn run(self) -> Result<Value> {
        let p = store::load(&self.project)?;
        let (first, last) = (self.first.unwrap_or(p.first), self.last.unwrap_or(p.last));
        p.range(first, last)?;
        let reference = self.reference.unwrap_or(first);
        p.range(reference, reference)?;
        ensure!(
            self.atlas.is_none_or(|n| (64..=4096).contains(&n)),
            "atlas must be 64..4096"
        );
        ensure!(
            !self.no_maps || (self.channel.is_none() && self.atlas.is_none()),
            "atlas and channel require maps"
        );
        ensure!(
            self.no_maps || (p.width as u64) * (p.height as u64) <= 4096 * 4096,
            "maps support up to 16 megapixels per frame"
        );
        if let Some(ref name) = self.channel {
            ensure!(
                name == "alpha" || p.channels().iter().any(|c| c == name),
                "unknown channel {name}"
            );
        }
        let output = store::resolve(&self.output)?;
        ensure!(!output.try_exists()?, "choose a new surface directory");
        let parent = output.parent().context("missing parent")?;
        fs::create_dir_all(parent)?;
        let tmp = tempfile::Builder::new()
            .prefix(".roto-surface-")
            .tempdir_in(parent)?;
        let dir = tmp.path();
        let mut mesh = self.read_mesh(&p, dir, last.max(reference))?;
        let fallback = mesh.uv.is_empty();
        mesh.projected_uv = fallback;
        let r = mesh.pose(reference)?;
        if fallback {
            ensure!(self.atlas.is_none(), "inverse atlas requires authored UVs");
            mesh.uv = r
                .vertices
                .iter()
                .map(|&v| mesh.st(r.camera.project(v)))
                .collect();
        }
        let range = |n| {
            mesh.frames
                .binary_search_by_key(&n, |p| p.frame)
                .ok()
                .with_context(|| format!("no solved mesh for frame {n}"))
        };
        let poses = &mesh.frames[range(first)?..=range(last)?];
        let geometry = geometry::write(dir, &mesh, poses, p.fps, self.obj)?;
        let mut stats = Value::Null;
        if !self.no_maps {
            stats = raster::write(
                dir,
                &mesh,
                poses,
                mesh.pose(reference)?,
                &p,
                self.channel.as_deref(),
                self.atlas,
            )?;
        }
        let mut report = json!({
            "version":1,"provider":mesh.provider,"first":first,"last":last,"frames":poses.len(),"fps":p.fps,
            "width":p.width,"height":p.height,"reference":reference,"channel":self.channel,
            "projection":poses[0].camera.projection,"vertices":poses[0].vertices.len(),"triangles":mesh.triangles.len(),
            "uv_source":if fallback {"reference_projection"}else{"mesh"},
            "camera":"camera.json","scene":"surface.usda","coordinates":geometry,"maps":stats,
        });
        if self.obj {
            report["obj"] = json!("mesh.####.obj");
        }
        if self.solver.is_some() {
            report["mesh"] = json!("mesh.json");
        }
        fs::write(
            dir.join("manifest.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;
        ensure!(
            !output.try_exists()?,
            "surface output appeared during export"
        );
        fs::rename(dir, &output)?;
        report["output"] = json!(output);
        Ok(report)
    }
}
