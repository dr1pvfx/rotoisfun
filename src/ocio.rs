//! Prepare one shared, display-referred plate for RGB consumers. Keep the
//! original float sequence and all matte channels outside the view transform.
use crate::{api::Run, media, store};
use anyhow::{Context, Result, ensure};
use clap::Args;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::OnceLock,
};

struct Runtime {
    python: PathBuf,
    config: Option<PathBuf>,
}
static RUNTIME: OnceLock<Runtime> = OnceLock::new();

pub fn register(python: Option<PathBuf>, config: Option<PathBuf>) -> Result<()> {
    // Preserve a venv's bin/python symlink. Resolving it loses pyvenv.cfg.
    let python = match python {
        Some(p) => std::path::absolute(p)?,
        None => crate::grade::interpreter()
            .map(PathBuf::from)
            .unwrap_or_else(|| "python3".into()),
    };
    let config = config.map(std::fs::canonicalize).transpose()?;
    ensure!(
        config.as_ref().is_none_or(|p| p.is_file()),
        "expected an OCIO config file"
    );
    ensure!(
        RUNTIME.set(Runtime { python, config }).is_ok(),
        "OCIO runtime already set"
    );
    Ok(())
}

pub(crate) fn python() -> &'static std::path::Path {
    &RUNTIME.get().expect("registered OCIO runtime").python
}
pub(crate) fn show() -> Option<&'static std::path::Path> {
    RUNTIME.get()?.config.as_deref()
}
fn first() -> i32 {
    1001
}
fn builtin() -> String {
    "ocio://studio-config-latest".to_owned()
}

#[derive(Debug, Default, Args, Deserialize, JsonSchema)]
pub struct ModelOptions {
    /// Input encoding, e.g. ACEScg, ARRI LogC4, srgb, rec709, pq2020 or hlg2020. Default uses tags.
    #[arg(long)]
    pub input_space: Option<String>,
    /// OCIO built-in config URI or show for the trusted startup config.
    #[arg(long)]
    pub config: Option<String>,
    /// Source alpha convention. associated, straight or ignore.
    #[arg(long)]
    pub alpha: Option<String>,
    /// Source RGB layer name for managed EXR.
    #[arg(long)]
    pub layer: Option<String>,
    /// Source part number, zero-based.
    #[arg(long)]
    pub subimage: Option<u32>,
}

pub fn prepare_model(
    source: &str,
    first: i32,
    last: Option<i32>,
    output: &Path,
    options: ModelOptions,
) -> Result<Value> {
    Ocio {
        action: "prepare".into(),
        source: Some(source.to_owned()),
        first,
        last,
        output: Some(output.to_owned()),
        config: options.config.unwrap_or_else(builtin),
        input_space: options.input_space,
        alpha: options.alpha,
        layer: options.layer,
        subimage: options.subimage.unwrap_or(0),
        display: None,
        view: None,
        target_space: None,
        exposure: 0.,
        channels: None,
        movie_start: None,
    }
    .run()
}

#[derive(Debug, Args, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Ocio {
    /// inspect lists spaces, displays, views, parts and channels. prepare writes aligned RGB16 PNGs.
    #[arg(value_parser = ["inspect","prepare"])]
    action: String,
    /// Built-in ocio:// URI, or show for the trusted startup --ocio-config.
    #[arg(long, default_value_t=builtin())]
    #[serde(default = "builtin")]
    config: String,
    /// Movie, image or sequence (#### or %04d). Inspect reads metadata and the model view.
    #[arg(long)]
    #[serde(skip_serializing)]
    source: Option<String>,
    /// Movie decode index mapped to first. Defaults to zero.
    #[arg(long)]
    movie_start: Option<u32>,
    #[arg(long, default_value_t = 1001, allow_negative_numbers = true)]
    #[serde(default = "first")]
    first: i32,
    /// Required for sequences in prepare. Missing frames fail the entire job.
    #[arg(long, allow_negative_numbers = true)]
    #[serde(skip_serializing)]
    last: Option<i32>,
    /// New directory for plate.####.png and manifest.json.
    #[arg(long)]
    output: Option<PathBuf>,
    #[arg(long)]
    input_space: Option<String>,
    #[arg(long)]
    display: Option<String>,
    #[arg(long)]
    view: Option<String>,
    /// Output encoding instead of display/view. Proxy is bounded to 0..1.
    #[arg(long)]
    target_space: Option<String>,
    /// Stops applied in the scene_linear role before the view.
    #[arg(long, default_value_t = 0., allow_negative_numbers = true)]
    #[serde(default)]
    exposure: f64,
    /// Zero-based part number.
    #[arg(long, default_value_t = 0)]
    #[serde(default)]
    subimage: u32,
    /// Layer prefix such as beauty. Omit for R G B [A].
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    layer: Option<String>,
    /// Explicit RGB or RGBA channel names in this order, instead of layer.
    #[arg(long,num_args=3..=4)]
    #[serde(skip_serializing_if = "Option::is_none")]
    channels: Option<Vec<String>>,
    /// associated (unpremultiply), straight or ignore.
    #[arg(long)]
    #[serde(skip_serializing_if = "Option::is_none")]
    alpha: Option<String>,
}

impl Ocio {
    fn request(mut self, rt: &Runtime) -> Result<Value> {
        let prepare = self.action == "prepare";
        ensure!(
            prepare || self.action == "inspect",
            "choose inspect or prepare"
        );
        if self.config == "show" {
            self.config = rt
                .config
                .as_ref()
                .context("set --ocio-config at startup for config show")?
                .to_str()
                .context("non-UTF8 OCIO config path")?
                .to_owned();
        } else {
            let name = self
                .config
                .strip_prefix("ocio://")
                .context("use a built-in ocio:// config or show")?;
            ensure!(
                !name.is_empty()
                    && name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b)),
                "invalid built-in OCIO config name"
            );
        }
        let mut files = vec![];
        if prepare {
            self.source.as_ref().context("prepare requires source")?;
            let out = store::resolve(self.output.as_deref().context("prepare requires output")?)?;
            ensure!(
                !out.try_exists()? && !out.is_symlink(),
                "choose a new output directory"
            );
            self.output = Some(out);
        } else {
            ensure!(
                self.output.is_none() && self.last.is_none(),
                "inspect takes one frame and no output"
            );
        }
        let mut movie = false;
        if let Some(src) = &self.source {
            movie = media::movie(std::path::Path::new(src));
            let last = self.last.unwrap_or(self.first);
            ensure!(
                (-10_000_000..=10_000_000).contains(&self.first)
                    && (self.first..=10_000_000).contains(&last)
                    && last - self.first < 100_000,
                "expected 1..100000 frames within project limits"
            );
            if prepare {
                let seq = media::pattern(src, self.first)? != media::pattern(src, self.first + 1)?;
                ensure!(
                    !seq || self.last.is_some(),
                    "set last for a numbered sequence"
                );
                ensure!(
                    movie || seq || last == self.first,
                    "use #### or %04d to prepare multiple frames"
                );
            }
            for n in self.first..=if movie { self.first } else { last } {
                let path = media::pattern(src, n)?;
                ensure!(path.is_file(), "missing plate frame {n}");
                files.push(path);
            }
        }
        ensure!(
            self.movie_start.is_none() || (movie && prepare),
            "movie_start requires a movie and prepare"
        );
        let last = self.last;
        let mut req = serde_json::to_value(self)?;
        if movie {
            req["movie"] = json!(true);
            req["last"] = json!(last);
        }
        req["files"] = json!(files);
        Ok(req)
    }
}

impl Run for Ocio {
    fn run(self) -> Result<Value> {
        let rt = RUNTIME.get().context("OCIO not initialized")?;
        let req = self.request(rt)?;
        let bytes = serde_json::to_vec(&req)?;
        ensure!(
            bytes.len() <= 16 * 1024 * 1024,
            "shorten plate paths or split the sequence"
        );
        let mut cmd = Command::new(&rt.python);
        let bundle = tempfile::tempdir()?;
        crate::grade::bundle(bundle.path())?;
        cmd.args(["-I", "-B"])
            .arg(bundle.path().join("ocio_plate.py"))
            .env_remove("ROTOISFUN_OCIO_CONFIG")
            .env_remove("ROTOISFUN_ROOT")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(root) = store::root() {
            cmd.env("ROTOISFUN_ROOT", root);
        }
        if let Some(path) = &rt.config {
            cmd.env("ROTOISFUN_OCIO_CONFIG", path);
        }
        let mut child = cmd
            .spawn()
            .context("start OCIO Python, see guide color and --ocio-python")?;
        let write = child.stdin.take().unwrap().write_all(&bytes);
        let output = child.wait_with_output()?;
        ensure!(
            output.status.success(),
            "OCIO failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        write?;
        let mut result: Value =
            serde_json::from_slice(&output.stdout).context("invalid OCIO reply")?;
        if req["action"] == "prepare" {
            result["render"] = json!({"exr_origin":[result["display_window"][0],result["display_window"][1]],"pixel_aspect":result["pixel_aspect"]});
            result["init"] =
                json!({"source":result["source"],"first":result["first"],"last":result["last"]});
            if result["fps"].is_number() {
                result["init"]["fps"] = result["fps"].clone();
            }
        }
        Ok(result)
    }
}
