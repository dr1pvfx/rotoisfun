mod api;
mod assess;
mod backends;
mod edit;
mod evidence;
mod fusion;
mod gmask;
mod grade;
mod guided;
mod hdri;
mod helpers;
mod hosts;
mod lettering;
mod matchmove;
mod matte_alignment;
mod matte_check;
mod matte_metrics;
mod matte_views;
mod mcp;
mod media;
mod model;
mod motion;
mod motion_qc;
mod ocio;
mod plate;
mod refine;
mod render;
mod review_gif;
mod sample_key;
mod source_render;
mod store;
mod surface;
mod temporal;
mod trace;
mod track;
mod viewer;
use anyhow::{Result, ensure};
use api::*;
use clap::{Parser, Subcommand};
use serde_json::{Value, json};
use std::{
    fs,
    io::{Read, Write},
    path::PathBuf,
};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(flatten)]
    grading: grade::Options,
    /// Register a trusted executable as NAME=PATH. Repeat for multiple helpers.
    #[arg(long = "register", global = true)]
    helpers: Vec<String>,
    /// Trusted inference profiles for ComfyUI or HTTP services. Read only at startup.
    #[arg(long, global = true)]
    backends: Option<PathBuf>,
    /// Register a trusted local geometry solver as NAME=EXECUTABLE.
    #[arg(long = "surface-solver", global = true)]
    surface_solvers: Vec<String>,
    /// Trusted local Python with OpenImageIO, numpy and PyOpenColorIO for ocio.
    #[arg(long, global = true)]
    ocio_python: Option<PathBuf>,
    /// Trusted show config including its LUTs. Select with config show.
    #[arg(long, global = true)]
    ocio_config: Option<PathBuf>,
    /// Upper bound for the shared CPU pool (defaults to available parallelism).
    #[arg(long, global = true)]
    threads: Option<usize>,
    #[command(subcommand)]
    command: Action,
}
#[derive(Subcommand)]
enum Action {
    /// Reconstruct an SDR movie as USD and MaterialX. Research only. Check model licenses before use.
    VideoScene(matchmove::VideoScene),
    /// Solve a camera, distortion maps and projected scene. See guide matchmove.
    Matchmove(Box<matchmove::Matchmove>),
    /// Prepare raster grading masks, optionally with source or OCIO-converted picture.
    GradePrep(Box<grade::Grade>),
    /// Separate a float EXR plate into clean RGB and a signed residual. See guide denoise.
    Denoise(Box<plate::Denoise>),
    /// Add a signed residual back to a clean plate or comp, optionally through a mask.
    Regrain(plate::Regrain),
    /// Estimate metric Z and near/mid/far masks. See guide depth and set --depth-model.
    Depth(Box<grade::Grade>),
    /// Build a linear lighting environment from a shot, bracket, panorama or chrome ball.
    Hdri(Box<hdri::Hdri>),
    /// Inspect named grading mattes in one EXR as a labeled PNG.
    GradePreview {
        #[command(flatten)]
        request: grade::Preview,
        #[arg(long)]
        output: PathBuf,
    },
    /// Read the live Resolve conform or attach verified external mattes.
    Resolve(grade::Resolve),
    /// Inspect color spaces or prepare a color-managed still or sequence.
    Ocio(Box<ocio::Ocio>),
    /// Create a new .roto shot.
    Init(Init),
    /// Read the inventory or fetch one shape.
    Inspect(Inspect),
    /// Scan every plate frame for difficulty and write numbered review sheets.
    Assess(assess::Assess),
    /// Read one page of per-frame signals and its PNG path.
    AssessPage(assess::AssessPage),
    /// Validate visual classifications and propose tools per target and interval.
    Plan(assess::Plan),
    /// Bake one reviewed target, check motion, try bounded repair and verify the result.
    Solve {
        #[command(flatten)]
        request: Box<refine::Solve>,
        /// Settings JSON file. See guide solve.
        #[arg(long, conflicts_with = "json")]
        settings: Option<PathBuf>,
        #[arg(long)]
        json: Option<String>,
    },
    /// Compare two versions against the plate and inspect selected warning locations.
    Evidence(evidence::Evidence),
    /// Write a labeled, synchronized matte comparison GIF.
    ReviewGif(review_gif::ReviewGif),
    /// Apply a JSON array of edits from stdin, a file, or --json.
    Apply {
        project: PathBuf,
        #[arg(long)]
        revision: u64,
        #[arg(long, conflicts_with = "json")]
        file: Option<PathBuf>,
        #[arg(long)]
        json: Option<String>,
    },
    /// Write a plate, composite, contour, density, overlap or difference PNG.
    Preview {
        #[command(flatten)]
        request: Preview,
        #[arg(long)]
        output: PathBuf,
    },
    /// Discover native motion models, optical flow engines and tracking controls.
    Trackers,
    /// Follow image features in either direction without changing any splines.
    TrackPoints {
        #[command(flatten)]
        request: motion::TrackPoints,
        /// JSON array of [x,y] pairs in plate pixels.
        #[arg(long)]
        points: String,
    },
    /// Solve plate motion and propagate one or more Bézier splines.
    Track {
        #[command(flatten)]
        request: motion::Track,
        /// New PNG for a dry-run overlay at --preview-frame.
        #[arg(long, requires = "preview_frame")]
        output: Option<PathBuf>,
    },
    /// Vectorize the main outline of a raster layer.
    Trace(Trace),
    /// Run a trusted local helper, configured inference profile or native matte helper.
    Assist {
        #[command(flatten)]
        request: Assist,
        #[arg(long, default_value = "{}")]
        options: String,
    },
    /// Combine a semantic matte with soft detail or export a refiner trimap.
    Fuse(fusion::Fuse),
    /// Track, clean, refine, stabilize and composite a matte in a new directory.
    Refine {
        #[command(flatten)]
        request: Box<refine::Refine>,
        /// JSON recipe file, see guide refinement.
        #[arg(long, conflicts_with = "json")]
        recipe: Option<PathBuf>,
        /// Inline JSON recipe.
        #[arg(long)]
        json: Option<String>,
    },
    /// Export animated mesh, camera, normals, UVs and reference-frame ST maps.
    Surface(surface::Surface),
    /// List registered helpers, Hugging Face model sources and research restrictions.
    Models,
    /// Read the embedded agent workflow, recipes, or edge and motion guidance.
    Guide(Guide),
    /// Render RGBA PNG, grayscale PNG splits or split-channel EXR sequences.
    Render(Render),
    /// Write a Nuke .nk, Flame GMask Tracer .mask or Flame Batch .py.
    Export(Export),
    /// Check plate decoding, matte coverage and temporal stability across a range.
    Qc(Qc),
    /// Check topology, edge quality, temporal stability and optional reference agreement.
    MatteCheck(matte_check::Check),
    /// Print JSON Schema for project, edits, solve, grading, depth, matchmove, hdri, denoise, regrain or recipe.
    Schema {
        #[arg(default_value = "project")]
        kind: String,
    },
    /// Open a local spline workspace. Prints a private loopback URL.
    Serve {
        project: PathBuf,
        /// Allow lighting with this matchmove solution directory and its lens maps.
        #[arg(long)]
        matchmove: Option<PathBuf>,
        /// Frame in that solve corresponding to the first project frame.
        #[arg(long, requires = "matchmove", allow_negative_numbers = true)]
        camera_first: Option<i32>,
        #[arg(long, default_value_t = 0)]
        port: u16,
    },
    /// Start the native stdio MCP server.
    Mcp {
        #[arg(long, default_value = ".")]
        root: PathBuf,
    },
}
fn execute(cli: Cli) -> Result<Option<Value>> {
    grade::register(cli.grading)?;
    ocio::register(cli.ocio_python, cli.ocio_config)?;
    helpers::register(cli.helpers, cli.backends)?;
    surface::register(cli.surface_solvers)?;
    if let Some(threads) = cli.threads {
        ensure!(threads > 0, "threads must be positive");
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()?;
    }
    let v = match cli.command {
        Action::VideoScene(p) => p.run()?,
        Action::Matchmove(p) => p.run()?,
        Action::GradePrep(p) => p.run()?,
        Action::Denoise(p) => p.run()?,
        Action::Regrain(p) => p.run()?,
        Action::Depth(p) => p.depth_only().run()?,
        Action::Hdri(p) => p.run()?,
        Action::GradePreview { request, output } => {
            ensure!(
                output.extension().is_some_and(|s| s == "png"),
                "use a new .png output"
            );
            let (mut meta, png) = request.image()?;
            fs::File::create_new(&output)?.write_all(&png)?;
            meta["output"] = json!(output);
            meta
        }
        Action::Resolve(p) => p.run()?,
        Action::Ocio(p) => p.run()?,
        Action::Init(p) => p.run()?,
        Action::Inspect(p) => p.run()?,
        Action::Assess(p) => p.run()?,
        Action::AssessPage(p) => p.image()?.0,
        Action::Plan(p) => p.run()?,
        Action::Solve {
            mut request,
            settings,
            json,
        } => {
            if let Some(path) = settings {
                request.settings = serde_json::from_slice(&fs::read(path)?)?;
            }
            if let Some(raw) = json {
                request.settings = serde_json::from_str(&raw)?;
            }
            request.run()?
        }
        Action::Evidence(p) => p.run()?,
        Action::ReviewGif(p) => p.run()?,
        Action::Apply {
            project,
            revision,
            file,
            json: raw,
        } => {
            let mut s = String::new();
            if let Some(raw) = raw {
                s = raw
            } else if let Some(path) = file {
                s = fs::read_to_string(path)?
            } else {
                std::io::stdin().read_to_string(&mut s)?;
            }
            Apply {
                project,
                revision,
                edits: serde_json::from_str(&s)?,
            }
            .run()?
        }
        Action::Preview { request, output } => {
            ensure!(
                output.extension().is_some_and(|s| s == "png"),
                "preview output must end in .png"
            );
            let (mut v, bytes) = request.image()?;
            fs::File::create_new(&output)?.write_all(&bytes)?;
            v["output"] = json!(output);
            v
        }
        Action::Trace(p) => p.run()?,
        Action::Trackers => motion::list(),
        Action::TrackPoints {
            mut request,
            points,
        } => {
            request.points = serde_json::from_str(&points)?;
            request.run()?
        }
        Action::Track { request, output } => {
            ensure!(
                request.preview_frame.is_some() == output.is_some(),
                "pair --preview-frame with --output"
            );
            ensure!(
                output
                    .as_ref()
                    .is_none_or(|p| p.extension().is_some_and(|s| s == "png")),
                "preview output must end in .png"
            );
            let (mut report, image) = request.solve()?;
            if let (Some(output), Some(image)) = (output, image) {
                fs::File::create_new(&output)?.write_all(&image)?;
                report["preview"]["output"] = json!(output);
            }
            report
        }
        Action::Assist {
            mut request,
            options,
        } => {
            request.options = serde_json::from_str(&options)?;
            request.run()?
        }
        Action::Fuse(p) => p.run()?,
        Action::Refine {
            mut request,
            recipe,
            json,
        } => {
            if let Some(path) = recipe {
                request.recipe = serde_json::from_slice(&fs::read(path)?)?;
            }
            if let Some(raw) = json {
                request.recipe = serde_json::from_str(&raw)?;
            }
            request.run()?
        }
        Action::Surface(p) => p.run()?,
        Action::Models => helpers::list(),
        Action::Guide(p) => p.run()?,
        Action::Render(p) => p.run()?,
        Action::Export(p) => p.run()?,
        Action::Qc(p) => p.run()?,
        Action::MatteCheck(p) => p.run()?,
        Action::Schema { kind } => match kind.as_str() {
            "project" => json!(schemars::schema_for!(model::Project)),
            "edits" => json!(schemars::schema_for!(Vec<edit::Edit>)),
            "recipe" => json!(schemars::schema_for!(refine::Recipe)),
            "hdri" => json!(schemars::schema_for!(hdri::Hdri)),
            "solve" => json!(schemars::schema_for!(refine::Settings)),
            "matchmove" => json!(schemars::schema_for!(matchmove::Matchmove)),
            "denoise" => json!(schemars::schema_for!(plate::Denoise)),
            "regrain" => json!(schemars::schema_for!(plate::Regrain)),
            "grading" | "depth" => json!(schemars::schema_for!(grade::Grade)),
            _ => anyhow::bail!(
                "choose project, edits, solve, grading, depth, matchmove, hdri, denoise, regrain or recipe"
            ),
        },
        Action::Serve {
            project,
            port,
            matchmove,
            camera_first,
        } => {
            viewer::serve(&project, port, matchmove.as_deref(), camera_first)?;
            return Ok(None);
        }
        Action::Mcp { root } => {
            store::restrict(&root)?;
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()?
                .block_on(mcp::serve())?;
            return Ok(None);
        }
    };
    Ok(Some(v))
}
fn main() {
    match execute(Cli::parse()) {
        Ok(Some(v)) => println!("{v}"),
        Ok(None) => {}
        Err(e) => {
            eprintln!("{}", json!({"error":format!("{e:#}")}));
            std::process::exit(1)
        }
    }
}
