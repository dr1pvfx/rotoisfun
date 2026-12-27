//! Single-pass plate triage. Keep pixel evidence separate from the vision
//! agent's semantic decisions. Only one page of RGB thumbnails lives in memory.
mod metrics;
mod plan;
mod sheet;

pub use plan::Plan;
pub(crate) use plan::{Profile, reviewed};

use crate::{api::Run, media, model::Project, store};
use anyhow::{Context, Result, ensure};
use clap::Args;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use sheet::{PAGE_SIZE, Sheet};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Assess {
    project: PathBuf,
    /// New directory for assessment.json and numbered JSON/PNG contact sheets.
    #[arg(long)]
    output: PathBuf,
    /// Optional fixed [left, top, width, height] in full plate pixels.
    #[arg(long, num_args = 4)]
    #[serde(default)]
    crop: Vec<u32>,
}

#[derive(Debug, Args, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AssessPage {
    /// Directory returned by assess.
    assessment: PathBuf,
    /// One-based page, up to 12 consecutive frames per sheet.
    #[arg(long)]
    page: usize,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "lowercase")]
enum Difficulty {
    Easy,
    Medium,
    Hard,
}

#[derive(Serialize, Deserialize)]
struct Frame {
    frame: i32,
    difficulty: Difficulty,
    reasons: Vec<String>,
    signals: metrics::Metrics,
}

impl Frame {
    fn new(frame: i32, m: metrics::Metrics) -> Self {
        let mut reasons = Vec::new();
        for (signal, reason) in [
            (m.cut_candidate, "possible_cut_or_flash"),
            (m.change >= 0.08 && !m.cut_candidate, "large_change"),
            (m.fine_detail, "fine_detail"),
            (m.soft_edges, "soft_edges"),
            (m.low_contrast, "low_contrast"),
        ] {
            if signal {
                reasons.push(reason.into());
            }
        }
        let difficulty = if m.cut_candidate || m.change >= 0.18 || reasons.len() >= 2 {
            Difficulty::Hard
        } else if reasons.is_empty() {
            Difficulty::Easy
        } else {
            Difficulty::Medium
        };
        Self {
            frame,
            difficulty,
            reasons,
            signals: m,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Index {
    id: String,
    revision: u64,
    source: String,
    first: i32,
    last: i32,
    size: [u32; 2],
    crop: [u32; 4],
    pages: usize,
    difficulty: BTreeMap<Difficulty, usize>,
    backing_candidates: BTreeMap<String, usize>,
    cut_count: usize,
    first_cut_candidates: Vec<i32>,
}

impl Index {
    fn new(p: &Project, crop: &[u32]) -> Result<Self> {
        let source = p.source.clone().context("assess requires a linked plate")?;
        let [x, y, w, h] = if crop.is_empty() {
            [0, 0, p.width, p.height]
        } else {
            crop.try_into()
                .context("crop needs left, top, width, height")?
        };
        ensure!(
            w > 0
                && h > 0
                && w <= p.width
                && h <= p.height
                && x <= p.width - w
                && y <= p.height - h,
            "crop outside plate"
        );
        Ok(Self {
            id: uuid::Uuid::new_v4().to_string(),
            revision: p.revision,
            source,
            first: p.first,
            last: p.last,
            size: [p.width, p.height],
            crop: [x, y, w, h],
            pages: page_count(p.first, p.last),
            difficulty: BTreeMap::new(),
            backing_candidates: BTreeMap::new(),
            cut_count: 0,
            first_cut_candidates: Vec::new(),
        })
    }

    fn bounds(&self, page: usize) -> Result<(i32, i32)> {
        ensure!(
            (1..=self.pages).contains(&page),
            "page must be 1..={}",
            self.pages
        );
        let start = self.first + ((page - 1) * PAGE_SIZE) as i32;
        Ok((start, self.last.min(start + PAGE_SIZE as i32 - 1)))
    }

    fn load(dir: &Path) -> Result<Self> {
        let index: Self = read_json(&dir.join("assessment.json"))?;
        ensure!(
            index.first >= -10_000_000
                && index.last <= 10_000_000
                && index.first <= index.last
                && index.last - index.first <= 1_000_000
                && index.pages == page_count(index.first, index.last),
            "invalid assessment range"
        );
        Ok(index)
    }

    fn read_page(&self, dir: &Path, n: usize) -> Result<Page> {
        let (first, last) = self.bounds(n)?;
        let page: Page = read_json(&dir.join(format!("page-{n:06}.json")))?;
        ensure!(
            page.id == self.id && page.frames.iter().map(|r| r.frame).eq(first..=last),
            "wrong assessment or nonconsecutive rows on page {n}"
        );
        Ok(page)
    }
}

fn page_count(first: i32, last: i32) -> usize {
    ((last - first + 1) as usize).div_ceil(PAGE_SIZE)
}

#[derive(Serialize, Deserialize)]
struct Page {
    id: String,
    frames: Vec<Frame>,
}

fn read_limited(path: &Path, max: u64) -> Result<Vec<u8>> {
    let file =
        File::open(store::resolve(path)?).with_context(|| format!("reading {}", path.display()))?;
    ensure!(file.metadata()?.is_file(), "expected an assessment file");
    let mut bytes = vec![];
    file.take(max + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= max, "oversize assessment file");
    Ok(bytes)
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    Ok(serde_json::from_slice(&read_limited(path, 256 * 1024)?)?)
}

impl Run for Assess {
    fn run(self) -> Result<Value> {
        let p = store::load(&self.project)?;
        Self::scan(&p, &self.crop, &self.output)
    }
}

impl Assess {
    /// Also used by HDRI prep so both workers see the same saved revision.
    pub(crate) fn scan(p: &Project, crop: &[u32], output: &Path) -> Result<Value> {
        let mut index = Index::new(p, crop)?;
        let out = store::resolve(output)?;
        ensure!(!out.try_exists()?, "use a new assessment directory");
        let parent = out.parent().context("missing output parent")?;
        fs::create_dir_all(parent)?;
        let temp = tempfile::Builder::new()
            .prefix(".assess-")
            .tempdir_in(parent)?;
        let mut previous = None;
        for n in 1..=index.pages {
            let (first, last) = index.bounds(n)?;
            let mut sheet = Sheet::new(index.crop, (last - first + 1) as usize);
            let mut frames = Vec::with_capacity(PAGE_SIZE);
            for f in first..=last {
                let rgb = media::plate(p, f).with_context(|| format!("assessing frame {f}"))?;
                let (metrics, sample) = metrics::measure(&rgb, index.crop, previous.as_ref());
                previous = Some(sample);
                if let Some(color) = &metrics.backing {
                    *index.backing_candidates.entry(color.clone()).or_default() += 1;
                }
                if metrics.cut_candidate {
                    index.cut_count += 1;
                    if index.first_cut_candidates.len() < 32 {
                        index.first_cut_candidates.push(f);
                    }
                }
                let row = Frame::new(f, metrics);
                *index.difficulty.entry(row.difficulty).or_default() += 1;
                frames.push(row);
                sheet.push(f, &rgb);
            }
            fs::write(temp.path().join(format!("page-{n:06}.png")), sheet.png()?)?;
            let page = Page {
                id: index.id.clone(),
                frames,
            };
            fs::write(
                temp.path().join(format!("page-{n:06}.json")),
                serde_json::to_vec(&page)?,
            )?;
        }
        serde_json::to_writer_pretty(File::create(temp.path().join("assessment.json"))?, &index)?;
        fs::rename(temp.path(), &out)?;
        let mut report = json!(index);
        report["assessment"] = json!(output);
        report["frames_scanned"] = json!(p.last - p.first + 1);
        report["next"] = json!(
            "Inspect every assess_page 1..pages. Confirm target, backing, difficulty and exceptions per frame. Use plan with gapless labels. No screen or cut is confirmed by pixel statistics."
        );
        Ok(report)
    }
}

impl AssessPage {
    pub fn image(self) -> Result<(Value, Vec<u8>)> {
        let dir = &self.assessment;
        let index = Index::load(dir)?;
        let page = index.read_page(dir, self.page)?;
        let path = dir.join(format!("page-{:06}.png", self.page));
        let bytes = read_limited(&path, 8 << 20)?;
        ensure!(
            bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
            "expected PNG sheet"
        );
        let next = (self.page < index.pages).then_some(self.page + 1);
        Ok((
            json!({"page":self.page,"pages":index.pages,"next_page":next,
            "sheet":path,"crop":index.crop,"frames":page.frames}),
            bytes,
        ))
    }
}
