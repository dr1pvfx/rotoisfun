//! Compile the reviewed visual decisions for one target into a normal,
//! inspectable refinement bake. A plan supplies no executable helper options.
use super::*;
use crate::assess::{self, Profile};
use std::sync::{Arc, Mutex};
mod review;
pub(super) use review::Review;

#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
#[group(id = "SolveRequest")]
pub struct Solve {
    project: PathBuf,
    /// Saved JSON output of plan. Keep the assessment directory.
    #[arg(long)]
    plan: PathBuf,
    #[arg(long)]
    target: String,
    /// Existing channel or unused selector name. Defaults to target.
    #[arg(long)]
    base: Option<String>,
    #[arg(long)]
    revision: u64,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    first: Option<i32>,
    #[arg(long)]
    last: Option<i32>,
    /// Preview routing, control channels and helper readiness without inference or writes.
    #[arg(long)]
    #[serde(default)]
    dry_run: bool,
    #[arg(skip)]
    #[serde(default)]
    pub settings: Settings,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    /// Explicit helper and prompts, e.g. sam2 or sam3. Omit for a channel or native key.
    selector: Option<Helper>,
    /// Whole-person hair solve. Require ViTMatte and RVM unless explicitly replaced.
    portrait: bool,
    /// Optional trimap-conditioned helper, e.g. vitmatte, mematte or approved profile.
    refiner: Option<Helper>,
    /// Optional independent plate helper, e.g. rvm.
    detail: Option<Helper>,
    /// Previously baked soft detail. Mutually exclusive with detail.
    detail_channel: Option<String>,
    /// Reuse a baked soft base directly, skipping the initial trimap and refiner.
    reblend: bool,
    /// Opaque cleanup only in this animated region.
    cleanup_region: Option<String>,
    /// Expand the unknown band around fine gaps and flyaways with this channel.
    unknown: Option<String>,
    /// Animated 0..1 channel weighting the independent detail estimate.
    confidence: Option<String>,
    /// Fraction of independent detail to mix where supported.
    amount: Option<f32>,
    /// Inner and outer trimap widths in plate pixels. Defaults scale with resolution.
    band: Option<[u16; 2]>,
    /// Inner and outer widths for independent detail.
    detail_band: Option<[u16; 2]>,
    /// Downweight a second estimate around sparse strands. Defaults on for hair without confidence.
    adaptive: Option<bool>,
    /// Save a private RGB overlay of the first trimap.
    overlay: bool,
    /// Track/select and bake only the trimap and overlay for preflight.
    guide_only: bool,
    tracks: Vec<TrackPass>,
    /// Frames to lock during both temporal operations.
    pins: BTreeSet<i32>,
    /// Final ordered coverage operations. Disables the extra repair to protect holdouts.
    composite: Vec<Composite>,
    samples: Option<u32>,
    shutter: Option<f64>,
    /// Strength of edge stabilization. Zero bypasses. Defaults off for rigid, glass and keys.
    strength: Option<f32>,
    /// Try a bounded QC repair and recheck before recommending it. Defaults on for hair.
    repair: Option<bool>,
    /// Coverage checks on the final candidate. Use full-plate coordinates including when the selector uses a crop.
    anchors: Vec<crate::matte_check::Anchor>,
    /// Additional 16x16 tile origins [frame,x,y] to audit alongside detected events.
    tiles: Vec<[i32; 3]>,
}

fn local_helper(name: &str) -> Result<Helper> {
    ensure!(
        helpers::list()["backends"].get(name).is_none(),
        "{name} maps to a network profile. Name the approved helper explicitly in settings"
    );
    Ok(serde_json::from_value(json!({"helper":name}))?)
}

impl Run for Solve {
    fn run(self) -> Result<Value> {
        self.run_progress(Arc::default())
    }
}
impl Solve {
    pub(crate) fn run_progress(self, progress: Arc<Mutex<String>>) -> Result<Value> {
        *progress.lock().unwrap() = "validating plan and controls".into();
        let p = store::load(&self.project)?;
        crate::api::check(&p, self.revision)?;
        let first = self.first.unwrap_or(p.first);
        let last = self.last.unwrap_or(p.last);
        p.range(first, last)?;
        let route = assess::reviewed(&self.plan, &p, &self.target, first, last)?;
        let profile = route.profile;
        ensure!(
            profile != Profile::Absent,
            "target absent throughout. Leave this interval empty"
        );
        let base = self.base.unwrap_or_else(|| self.target.clone());
        let mut s = self.settings;
        crate::matte_check::validate_anchors(&s.anchors, &p, first, last)?;
        ensure!(
            !s.guide_only || s.anchors.is_empty(),
            "anchors require a final candidate"
        );
        let hair = profile == Profile::Hair;
        let screen = matches!(profile, Profile::Green | Profile::Blue);
        let fine = matches!(
            profile,
            Profile::Hair | Profile::Fur | Profile::Fine | Profile::Sky
        ) && !s.reblend;
        ensure!(
            !s.reblend
                || (!s.portrait && s.refiner.is_none() && s.selector.is_none() && !s.guide_only),
            "reblend expects a baked base with no selector, refiner, portrait preset or guide_only"
        );
        ensure!(
            !s.portrait || hair,
            "portrait needs a reviewed hair target on natural backing"
        );
        ensure!(
            s.detail.is_none() || s.detail_channel.is_none(),
            "choose detail or detail_channel"
        );
        ensure!(
            s.tiles.len() <= 128
                && s.tiles.iter().all(|&[f, x, y]| {
                    (first..=last).contains(&f)
                        && (0..p.width as i32).contains(&x)
                        && (0..p.height as i32).contains(&y)
                }),
            "use at most 128 tile origins inside the requested range and plate"
        );
        let color = if profile == Profile::Blue {
            "blue"
        } else {
            "green"
        };
        if screen && !s.reblend && s.selector.is_none() && !p.channels().contains(&base) {
            s.selector = Some(serde_json::from_value(
                json!({"helper":"chroma","options":{"screen":color}}),
            )?);
        }
        if let Some(key) = &s.selector {
            key.check_screen(screen.then_some(color))?;
        }
        if s.portrait && !s.guide_only {
            if s.refiner.is_none() {
                s.refiner = Some(local_helper("vitmatte")?);
            }
            if s.detail.is_none() && s.detail_channel.is_none() {
                s.detail = Some(local_helper("rvm")?);
            }
        }
        let soft = fine || s.refiner.is_some() || s.guide_only;
        let detail = s.detail.is_some() || s.detail_channel.is_some();
        ensure!(
            soft || (s.unknown.is_none()
                && s.band.is_none()
                && s.cleanup_region.is_none()
                && !s.overlay),
            "trimap controls need a hair/sky solve, refiner or guide_only"
        );
        ensure!(
            s.guide_only
                || detail
                || (s.confidence.is_none()
                    && s.amount.is_none()
                    && s.detail_band.is_none()
                    && s.adaptive.is_none()),
            "detail controls need a detail estimate"
        );
        let scale = f64::from(p.width.min(p.height)) / 1080.;
        let px = |n: f64| (n * scale).round().clamp(1., 512.) as u16;
        let cleanup = if let Some(region) = s.cleanup_region {
            Cleanup {
                region: Some(region),
                fill_holes: (32. * scale * scale).round().clamp(1., 1_000_000.) as usize,
                remove_islands: (8. * scale * scale).round().clamp(1., 1_000_000.) as usize,
                ..Default::default()
            }
        } else {
            Cleanup::default()
        };
        let [erode, dilate] = s.band.unwrap_or_else(|| {
            if profile == Profile::Fine {
                [px(2.), px(7.)]
            } else if profile == Profile::Fur {
                [px(12.), px(36.)]
            } else if hair {
                [px(48.), px(96.)]
            } else {
                [px(8.), px(16.)]
            }
        });
        let band = Band {
            erode,
            dilate,
            unknown: s.unknown,
            overlay: if s.overlay || s.guide_only { 0.6 } else { 0. },
            ..Default::default()
        };
        let mut passes = vec![if s.guide_only {
            Pass::Trimap { band }
        } else if let Some(inference) = s.refiner {
            Pass::Model { inference, band }
        } else if fine {
            Pass::Native {
                band,
                smooth: Smooth::default(),
            }
        } else {
            Pass::Raw
        }];
        if !s.guide_only && detail {
            let [erode, dilate] = s.detail_band.unwrap_or_else(|| {
                if hair {
                    [px(92.), px(96.)]
                } else {
                    [px(6.), px(12.)]
                }
            });
            let adaptive = s.adaptive.unwrap_or(hair && s.confidence.is_none());
            let band = Band {
                erode,
                dilate,
                confidence: s.confidence,
                amount: s.amount.unwrap_or(if hair { 0.82 } else { 0.25 }),
                isolation_radius: if adaptive { px(40.).min(256) } else { 0 },
                ..Default::default()
            };
            passes.push(if let Some(inference) = s.detail {
                Pass::Estimate { inference, band }
            } else {
                Pass::Detail {
                    channel: s.detail_channel.unwrap(),
                    band,
                }
            });
        }
        let can_track = last - first >= 2 && p.width.min(p.height) >= 24 && !s.guide_only;
        let strength = s.strength.unwrap_or(match profile {
            Profile::Hair => 0.83,
            Profile::Deforming | Profile::Sky | Profile::Fur => 0.5,
            _ => 0.,
        });
        ensure!((0.0..=1.).contains(&strength), "strength must be 0..1");
        let stabilize = if strength > 0. && can_track {
            Some(serde_json::from_value(
                json!({"strength":strength,"edge_width":px(6.).min(64)}),
            )?)
        } else {
            None
        };
        let repair =
            can_track && s.repair.unwrap_or(hair && strength > 0.) && s.composite.is_empty();
        ensure!(
            !s.repair.unwrap_or(false) || s.composite.is_empty(),
            "a second repair would modify final artist corrections. Use stabilization before composite"
        );
        let recipe = Recipe {
            tracks: s.tracks,
            selector: s.selector,
            passes,
            cleanup,
            stabilize,
            cuts: route.cuts,
            absent: route.absent,
            pins: s.pins,
            motion_aware: can_track,
            composite: if s.guide_only { vec![] } else { s.composite },
            samples: s.samples.unwrap_or(1),
            shutter: s.shutter.unwrap_or(0.),
            ..Default::default()
        };
        if self.dry_run {
            Job {
                p: &p,
                recipe: &recipe,
                first,
                last,
                dir: &self.output,
            }
            .check(&base)?;
            let passes = recipe
                .passes
                .iter()
                .map(|pass| {
                    let (mode, helper) = match pass {
                        Pass::Estimate { inference, .. } => ("estimate", Some(&inference.helper)),
                        Pass::Model { inference, .. } => ("model", Some(&inference.helper)),
                        Pass::Trimap { .. } => ("trimap", None),
                        Pass::Native { .. } => ("native", None),
                        Pass::Detail { .. } => ("detail", None),
                        _ => ("raw", None),
                    };
                    json!({"mode":mode,"helper":helper,"band":pass.band()})
                })
                .collect::<Vec<_>>();
            return Ok(
                json!({"profile":profile,"first":first,"last":last,"base":base,"target":self.target,
                "selector":recipe.selector.as_ref().map(|h|&h.helper),"passes":passes,
                "absent":recipe.absent,"cuts":recipe.cuts,"stabilize":recipe.stabilize,
                "repair":repair,"anchors":s.anchors.len(),"dry_run":true}),
            );
        }
        let review = Review {
            profile,
            repair,
            tiles: s.tiles,
            anchors: s.anchors,
            target: self.target,
            guide_only: s.guide_only,
            progress,
        };
        Refine {
            project: self.project,
            first: Some(first),
            last: Some(last),
            revision: Some(self.revision),
            output: self.output,
            base,
            recipe,
        }
        .bake(Some(review))
    }
}
