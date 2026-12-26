//! Translate reviewed shot labels into per-part tool choices. The numeric
//! prescan supplies review cues, never the identity of a subject or screen.
use super::{Difficulty, Index};
use crate::{api::Run, helpers, store};
use anyhow::{Context, Result, ensure};
use clap::Args;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
};

#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    project: PathBuf,
    /// Directory from assess on this plate and revision.
    #[arg(long)]
    assessment: PathBuf,
    /// Visual review object. CLI takes the path to a JSON file.
    #[arg(long, value_parser=parse_file, value_name="FILE")]
    labels: Labels,
    /// Optional new JSON file recording labels and recommended tools.
    #[arg(long)]
    output: Option<PathBuf>,
}

fn parse_file(path: &str) -> Result<Labels> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Labels {
    /// Each named part needs ordered inclusive intervals covering the whole shot.
    targets: BTreeMap<String, Vec<Span>>,
    /// First frame AFTER each visually confirmed cut, including missed cuts.
    #[serde(default)]
    cuts: BTreeSet<i32>,
    /// Candidate frame numbers visually confirmed to be continuous action.
    #[serde(default)]
    dismissed: BTreeSet<i32>,
}

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Span {
    first: i32,
    last: i32,
    subject: Subject,
    screen: Screen,
    difficulty: Difficulty,
    /// What you saw at this edge that justifies the decision.
    note: String,
    #[serde(default)]
    risks: Vec<Risk>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum Subject {
    Rigid,
    Deforming,
    Hair,
    Fur,
    Fine,
    Atmosphere,
    Emission,
    Shadow,
    Reflection,
    Glass,
    Sky,
    Absent,
    Uncertain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
enum Screen {
    None,
    Green,
    Blue,
    Uncertain,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Risk {
    Blink,
    Occlusion,
    Blur,
    FineGaps,
    LowContrast,
    Perspective,
    Spill,
    Reflections,
}

impl Labels {
    fn validate(&self, index: &Index) -> Result<()> {
        ensure!(!self.targets.is_empty(), "supply at least one target");
        ensure!(
            self.cuts.is_disjoint(&self.dismissed),
            "a cut cannot also be dismissed"
        );
        for &f in self.cuts.union(&self.dismissed) {
            ensure!(
                f > index.first && f <= index.last,
                "invalid transition frame {f}"
            );
        }
        for (name, spans) in &self.targets {
            ensure!(!name.trim().is_empty(), "empty target name");
            let mut expected = index.first;
            for s in spans {
                ensure!(
                    s.first == expected && s.first <= s.last && s.last <= index.last,
                    "{name} needs ordered gapless intervals, expected frame {expected}"
                );
                ensure!(
                    !s.note.trim().is_empty(),
                    "{name} needs a visual reason at {expected}"
                );
                if let Some(cut) = self
                    .cuts
                    .range((
                        std::ops::Bound::Excluded(s.first),
                        std::ops::Bound::Included(s.last),
                    ))
                    .next()
                {
                    anyhow::bail!(
                        "{name} spans a confirmed cut at {cut}, start a new interval there"
                    );
                }
                ensure!(
                    s.subject != Subject::Sky || !matches!(s.screen, Screen::Green | Screen::Blue),
                    "{name} at {expected}: label a natural sky with screen none. For stage footage label the foreground."
                );
                expected = s.last + 1;
            }
            ensure!(
                expected == index.last + 1,
                "{name} missing frames {expected}..{}",
                index.last
            );
        }
        Ok(())
    }
}

fn route(s: &Span, available: &Value) -> Value {
    let has = |name: &str| {
        available
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v == name))
    };
    if s.subject == Subject::Absent {
        return json!({"method":"absent","actions":["End visible shapes and mask out raster coverage. Check for zero coverage. Restart on re-entry."]});
    }
    if s.subject == Subject::Uncertain || s.screen == Screen::Uncertain {
        return json!({"method":"review","actions":["Inspect full-size plate crops and adjacent frames. Resolve the subject and backing before solving."]});
    }
    let screen = s.screen != Screen::None;
    let mut actions = vec![];
    let mut key = Value::Null;
    if screen {
        key = if has("corridorkey2") {
            actions.push("CorridorKey 2 defaults here assume display-coded footage. Set linear to true for scene-linear sequences.");
            json!({"helper":"corridorkey2","options":{}})
        } else {
            actions.push("CorridorKey 2 is unregistered. Treat the native dominance key as a rough start and protect matching colors.");
            json!({"helper":"chroma","options":{"screen":s.screen}})
        };
        actions.push("Test the key on an isolated shot. Start refine with raw to preserve soft screen coverage. Composite garbage and core last. Inspect spill separately.");
    }
    let short = s.last - s.first < 2;
    let interrupted = s
        .risks
        .iter()
        .any(|r| matches!(r, Risk::Occlusion | Risk::Blink));
    let method = match s.subject {
        Subject::Rigid | Subject::Deforming if short => {
            actions.push("Key visible coverage directly on each frame. Check continuity into both neighbors.");
            "manual_keys"
        }
        Subject::Deforming if interrupted => {
            actions.push("Key the last clear pose, visible fragments and first clean reveal by hand. Keep propagation inside uninterrupted portions.");
            "manual_keys"
        }
        Subject::Rigid => {
            actions.push("Draw sparse Béziers. Probe fixed features with track_points, dry-run track auto, correct silhouette changes separately.");
            "rigid_splines"
        }
        Subject::Deforming => {
            actions.push("Key extremes per moving part. Test bidirectional track flow between anchors and inspect reverse disagreement.");
            "bracketed_flow"
        }
        Subject::Hair => {
            actions.push("Keep a selector and continuous strand coverage. Use refine with a core and holdouts. Compare finished to stable with motion-aware qc, including moving gaps.");
            "soft_detail"
        }
        Subject::Fur => {
            actions.push("Separate the animal body and fine coat. Prompt against nearby animals. Anchor the core and use the smallest band that retains whiskers, plumage or fur. Hold out foreground grass. Avoid human detail models.");
            "coat_detail"
        }
        Subject::Fine => {
            actions.push("Split fine structures from the solid body. Test sample_key on a local patch and compare with a narrow trimap. Put a positive anchor on a wire and a negative one in its gap. Check at delivery resolution.");
            "fine_structure"
        }
        Subject::Atmosphere => {
            actions.push("Keep a soft density pass for smoke, spray or haze. Compare a local sample_key with a registered clean plate if available. Hold out hard edges. Avoid binarization and separate the source from its plume.");
            "density"
        }
        Subject::Emission => {
            actions.push("Separate the luminous core from halo and spill. Test sample_key with a local garbage mask. Request the original scene-linear emission for additive work. A clipped RGB plate cannot recover light energy.");
            "emission"
        }
        Subject::Shadow => {
            actions.push("Separate contact and penumbra from the caster. Compare a tracked clean surface against occluded areas. Use a dark foreground sample and a lit background in sample_key for uniform surfaces.");
            "shadow_density"
        }
        Subject::Reflection => {
            actions.push("Track the aperture independently. Exclude reflected motion from the planar fit. Mask highlights separately and request a clean plate or reflection AOV for physical separation.");
            "reflection"
        }
        Subject::Glass => {
            actions.push("Use the rim to define the aperture. Separate transmission, occupants and reflections. Verify fractional alpha over two backgrounds.");
            "transmission"
        }
        Subject::Sky => {
            actions.push("Follow roofs or terrain with splines on a clean skyline. For fine gaps, constrain a sky-white matte to that region. Check holes, reflections and clouds.");
            "sky_selection"
        }
        Subject::Absent | Subject::Uncertain => unreachable!(),
    };
    if matches!(s.subject, Subject::Hair | Subject::Fur | Subject::Fine)
        || (s.subject == Subject::Sky && (s.difficulty != Difficulty::Easy || !s.risks.is_empty()))
    {
        if has("sam3") {
            actions.push("Test a sam3 text selector and verify instance identity.");
        } else if has("sam2") {
            actions.push("Test a sam2 box selector against the requested part.");
        } else {
            actions.push("Use tracked selection shapes or import a matching selector.");
        }
        if !screen {
            if s.subject == Subject::Hair && has("rvm") {
                actions.push("For a whole person, try solve with a trimap refiner and independent RVM detail. Protect isolated strands and inspect gaps. Keep people models off unrelated targets.");
            }
            if has("vitmatte") {
                actions.push("Test a refine model pass with vitmatte. Inspect the trimap overlay and weak guides before widening the band.");
            }
            if has("mematte") {
                actions.push("Test mematte on the same trimap at full resolution. Compare gaps and soft detail before combining passes.");
            }
            if !has("vitmatte") && !has("mematte") {
                actions.push("Use refine with an aligned soft detail channel for fine edges. Compare against raw and native on the same frames.");
            }
        }
    }
    for risk in &s.risks {
        actions.push(match risk {
            Risk::Blink => "Inspect both lids independently. Clip irises to the visible opening and preserve true closures during temporal QC.",
            Risk::Occlusion => "Exclude the crossing and hold it out of each visible split. Reseed after occlusion.",
            Risk::Blur => "Match shutter to plate smear. Do not integrate baked-in blur twice.",
            Risk::FineGaps => "Inspect negative spaces at 1:1. Keep fine openings in the detail pass.",
            Risk::LowContrast => "Find a better reference on the same surface or key manually from both sides.",
            Risk::Perspective if !short && matches!(s.subject, Subject::Rigid | Subject::Glass) =>
                "Dry-run track planar on a single textured plane and inspect the corners.",
            Risk::Perspective => "Key changes of view at persistent landmarks. Check silhouette changes and self-occlusion.",
            Risk::Spill => "Protect matching colors with a core. Evaluate despill separately from coverage.",
            Risk::Reflections => "Exclude moving highlights from the solve and separate reflected coverage if requested.",
        });
    }
    actions.push(match s.difficulty {
        _ if short => "Verify the edge at full size and inspect transitions to adjacent intervals.",
        Difficulty::Easy => "Verify in-betweens and endpoints.",
        Difficulty::Medium => "Bracket the change and check the worst in-between before extending.",
        Difficulty::Hard => {
            "Test the hardest frame first. Inspect every affected edge at 1:1 over black and white."
        }
    });
    json!({"method":method,"key":key,"actions":actions})
}

impl Run for Plan {
    fn run(self) -> Result<Value> {
        let p = store::load(&self.project)?;
        let index = Index::load(&self.assessment)?;
        ensure!(
            index.revision == p.revision
                && p.source.as_ref() == Some(&index.source)
                && (p.first, p.last, [p.width, p.height]) == (index.first, index.last, index.size),
            "assessment does not match this plate, range or revision. Run assess again"
        );
        self.labels.validate(&index)?;
        let catalog = helpers::list();
        let available = &catalog["available"];
        let mut results = Vec::new();
        // Keep the frame metadata bounded, including for long movie plates.
        let mut cursors: Vec<_> = self
            .labels
            .targets
            .iter()
            .map(|(name, spans)| {
                (
                    name,
                    spans.iter().peekable(),
                    BTreeMap::<Difficulty, usize>::new(),
                )
            })
            .collect();
        let mut dismissed = self.labels.dismissed.clone();
        let mut needs_review = 0;
        for n in 1..=index.pages {
            let page = index.read_page(&self.assessment, n)?;
            for frame in page.frames {
                let f = frame.frame;
                if frame.signals.cut_candidate {
                    ensure!(
                        self.labels.cuts.contains(&f) || dismissed.remove(&f),
                        "inspect frames {} and {f}, then include {f} in cuts or dismissed",
                        f - 1
                    );
                }
                for (name, spans, counts) in &mut cursors {
                    let s = spans.peek().expect("validated coverage");
                    *counts.entry(frame.difficulty).or_default() += 1;
                    if f == s.last {
                        let tools = route(s, available);
                        if tools["method"] == "review" {
                            needs_review += 1;
                        }
                        results.push(json!({"target":name,"visual":s,"pixel_difficulty":counts,
                            "reset_at_cut":self.labels.cuts.contains(&s.first),"tools":tools}));
                        counts.clear();
                        spans.next();
                    }
                }
            }
        }
        ensure!(
            dismissed.is_empty(),
            "dismissed contains non-candidates: {dismissed:?}"
        );
        let report = json!({"assessment":store::resolve(&self.assessment)?,"assessment_id":index.id,
            "revision":p.revision,"first":p.first,"last":p.last,
            "targets":self.labels.targets.len(),"intervals":results,"needs_review":needs_review,
            "cuts":self.labels.cuts,"dismissed":self.labels.dismissed,"helpers":available,
            "next":"Resolve review intervals before solving. Test trackers and model readiness. Keep methods stable across continuous motion. Check every split with matte_check and qc."});
        if let Some(path) = self.output {
            ensure!(
                path.extension().is_some_and(|ext| ext == "json"),
                "plan output must end in .json"
            );
            let out = store::resolve(&path)?;
            let mut tmp =
                tempfile::NamedTempFile::new_in(out.parent().context("missing output parent")?)?;
            serde_json::to_writer_pretty(&mut tmp, &report)?;
            tmp.persist_noclobber(out)?;
        }
        Ok(report)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Profile {
    Rigid,
    Deforming,
    Hair,
    Fur,
    Fine,
    Atmosphere,
    Emission,
    Shadow,
    Reflection,
    Glass,
    Sky,
    Green,
    Blue,
    Absent,
}

pub(crate) struct Selection {
    pub profile: Profile,
    pub cuts: BTreeSet<i32>,
    pub absent: Vec<[i32; 2]>,
}

/// Read only the visual decisions. Never take model names, options or commands
/// from the file. Allow new spline revisions on an unchanged, assessed plate.
pub(crate) fn reviewed(
    path: &std::path::Path,
    p: &crate::model::Project,
    target: &str,
    first: i32,
    last: i32,
) -> Result<Selection> {
    #[derive(Deserialize)]
    struct Saved {
        assessment: PathBuf,
        assessment_id: String,
        cuts: BTreeSet<i32>,
        dismissed: BTreeSet<i32>,
        intervals: Vec<Interval>,
    }
    #[derive(Deserialize)]
    struct Interval {
        target: String,
        visual: Span,
    }
    let plan: Saved = serde_json::from_slice(&super::read_limited(path, 32 * 1024 * 1024)?)
        .context("use the JSON output of plan from this version")?;
    let index = Index::load(&plan.assessment)?;
    ensure!(
        plan.assessment_id == index.id
            && p.source.as_ref() == Some(&index.source)
            && (p.first, p.last, [p.width, p.height]) == (index.first, index.last, index.size),
        "plan and assessment must match this plate and full range"
    );
    let spans: Vec<_> = plan
        .intervals
        .into_iter()
        .filter(|v| v.target == target)
        .map(|v| v.visual)
        .collect();
    ensure!(!spans.is_empty(), "target {target:?} missing in plan");
    let labels = Labels {
        targets: BTreeMap::from([(target.to_owned(), spans)]),
        cuts: plan.cuts,
        dismissed: plan.dismissed,
    };
    labels.validate(&index)?;
    for n in 1..=index.pages {
        for row in index.read_page(&plan.assessment, n)?.frames {
            ensure!(
                !row.signals.cut_candidate
                    || labels.cuts.contains(&row.frame)
                    || labels.dismissed.contains(&row.frame),
                "unresolved cut at {}",
                row.frame
            );
        }
    }
    let mut profile = Profile::Absent;
    let mut absent = vec![];
    for span in &labels.targets[target] {
        let (a, b) = (span.first.max(first), span.last.min(last));
        if a > b {
            continue;
        }
        let next = match (span.subject, span.screen) {
            (Subject::Absent, _) => {
                absent.push([a, b]);
                continue;
            }
            (Subject::Uncertain, _) | (_, Screen::Uncertain) => {
                anyhow::bail!("resolve visual classification at {a}..{b} first")
            }
            (_, Screen::Green) => Profile::Green,
            (_, Screen::Blue) => Profile::Blue,
            (Subject::Hair, _) => Profile::Hair,
            (Subject::Fur, _) => Profile::Fur,
            (Subject::Fine, _) => Profile::Fine,
            (Subject::Atmosphere, _) => Profile::Atmosphere,
            (Subject::Emission, _) => Profile::Emission,
            (Subject::Shadow, _) => Profile::Shadow,
            (Subject::Reflection, _) => Profile::Reflection,
            (Subject::Rigid, _) => Profile::Rigid,
            (Subject::Deforming, _) => Profile::Deforming,
            (Subject::Glass, _) => Profile::Glass,
            (Subject::Sky, _) => Profile::Sky,
        };
        ensure!(
            profile == Profile::Absent || profile == next,
            "method changes at {a}. Solve separate first/last ranges for each material or backing"
        );
        profile = next;
    }
    Ok(Selection {
        profile,
        absent,
        cuts: labels
            .cuts
            .into_iter()
            .filter(|&f| f > first && f <= last)
            .collect(),
    })
}
