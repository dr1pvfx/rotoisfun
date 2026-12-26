//! Run registered helpers in isolated, frame-numbered sections. Only the
//! requested plate region and guidance reach the helper. Copy its alpha out
//! before dropping its scratch directory.
use super::*;
use crate::api::Assist;
use image::imageops;

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Helper {
    pub(super) helper: String,
    #[serde(default)]
    options: serde_json::Map<String, Value>,
    /// Optional selector mask prompt, exported as the raster ID "seed".
    pub(super) seed: Option<String>,
    /// Fixed plate region [left,top,width,height]. Prompts use padded crop coordinates.
    crop: Option<[u32; 4]>,
    #[serde(default)]
    padding: u32,
    /// Apply a linear-to-sRGB transfer to the RGB8 inference proxy only.
    #[serde(default)]
    srgb: bool,
}

impl Helper {
    pub(super) fn rect(&self, p: &Project) -> [u32; 4] {
        let [x, y, w, h] = self.crop.unwrap_or([0, 0, p.width, p.height]);
        let l = x.saturating_sub(self.padding);
        let t = y.saturating_sub(self.padding);
        [
            l,
            t,
            (x + w + self.padding).min(p.width) - l,
            (y + h + self.padding).min(p.height) - t,
        ]
    }

    pub(super) fn validate(&self, job: &Job, catalog: &Value, model: bool) -> Result<()> {
        if store::plate_manifest(job.p.source.as_deref()).is_some() {
            ensure!(
                !self.srgb,
                "managed model plate already has a viewing transform. Remove srgb"
            );
            ensure!(
                self.helper != "corridorkey2"
                    || self.options.get("linear") != Some(&Value::Bool(true)),
                "managed model plate is display-ready. Remove CorridorKey linear"
            );
        }
        ensure!(
            catalog["available"]
                .as_array()
                .is_some_and(|a| a.iter().any(|name| name == &self.helper)),
            "unregistered helper {:?}, check models",
            self.helper
        );
        ensure!(
            self.padding <= 4096 && (self.padding == 0 || self.crop.is_some()),
            "padding requires a crop and must be 0..4096"
        );
        if let Some([x, y, w, h]) = self.crop {
            ensure!(
                w > 0
                    && h > 0
                    && w <= job.p.width
                    && h <= job.p.height
                    && x <= job.p.width - w
                    && y <= job.p.height - h,
                "inference crop outside plate"
            );
        }
        ensure!(
            !self.options.contains_key("trimap"),
            "trimap is bound by the refinement pipeline"
        );
        if model {
            ensure!(self.seed.is_none(), "seed is for selector helpers only");
            ensure!(
                !matches!(
                    self.helper.as_str(),
                    "sam2" | "sam3" | "corridorkey2" | "guided" | "chroma" | "sample_key" | "rvm"
                ),
                "expected a trimap refiner, not a selector helper"
            );
        } else {
            ensure!(
                !matches!(self.helper.as_str(), "vitmatte" | "mematte" | "guided"),
                "use a selector helper to generate the base"
            );
        }
        if self.helper == "sam2" && self.options.get("manual") == Some(&Value::Bool(true)) {
            ensure!(
                self.seed.is_none() && self.options.contains_key("keyframes"),
                "manual SAM 2 needs point or box keyframes and no seed"
            );
        }
        if self.helper == "sam2"
            && let Some(keys) = self.options.get("keyframes")
        {
            let keys = keys
                .as_array()
                .context("expected a SAM 2 keyframes array")?;
            let mut numbers = BTreeSet::new();
            for key in keys {
                let f = key["frame"]
                    .as_i64()
                    .and_then(|v| i32::try_from(v).ok())
                    .context("each prompt needs an integer frame")?;
                ensure!(
                    f >= job.first && f <= job.last && !job.absent(f) && numbers.insert(f),
                    "invalid or duplicate SAM 2 prompt frame {f}"
                );
            }
            for (a, b) in self.segments(job) {
                ensure!(
                    numbers.range(a..=b).next().is_some(),
                    "missing SAM 2 prompt in visible interval {a}..{b}"
                );
            }
        }
        if matches!(self.helper.as_str(), "sam2" | "sam3")
            && let Some(frame) = self.options.get("frame")
        {
            let frame = frame
                .as_i64()
                .and_then(|v| i32::try_from(v).ok())
                .context("use an integer prompt frame")?;
            ensure!(
                matches!(self.segments(job).as_slice(), &[(a,b)] if (a..=b).contains(&frame)),
                "a single reference frame requires one visible interval containing the prompt"
            );
        }
        let profile = &catalog["backends"][&self.helper];
        if !profile.is_null() {
            ensure!(
                (profile["trimap"] == true) == model,
                "backend trimap configuration does not match the requested role"
            );
            ensure!(
                self.seed.is_none(),
                "backend selectors do not take seed rasters"
            );
        }
        Ok(())
    }

    fn segments(&self, job: &Job) -> Vec<(i32, i32)> {
        let mut sections = Vec::new();
        let mut f = job.first;
        while f <= job.last {
            if job.absent(f) {
                f += 1;
                continue;
            }
            let start = f;
            f += 1;
            while f <= job.last && !job.recipe.cuts.contains(&f) && !job.absent(f) {
                f += 1;
            }
            sections.push((start, f - 1));
        }
        sections
    }

    pub(super) fn run(&self, job: &Job, out: &str, trimap: Option<&str>) -> Result<()> {
        for &[a, b] in &job.recipe.absent {
            let clear = vec![0.; (job.p.width * job.p.height) as usize];
            for f in a..=b {
                job.write(out, f, &clear)?;
            }
        }
        for (start, end) in self.segments(job) {
            self.segment(job, out, trimap, start, end)
                .with_context(|| format!("{} on frames {start}..{end}", self.helper))?;
        }
        Ok(())
    }

    fn segment(
        &self,
        job: &Job,
        out: &str,
        trimap: Option<&str>,
        first: i32,
        last: i32,
    ) -> Result<()> {
        let scratch = tempfile::Builder::new()
            .prefix("inference-")
            .tempdir_in(job.dir)?;
        let dir = scratch.path().canonicalize()?;
        let [x, y, w, h] = self.rect(job.p);
        let crop = w != job.p.width || h != job.p.height;
        // A movie always begins at its own decoded index zero. Stage exact
        // source frames when a shot begins partway through that movie.
        let proxy = crop || self.srgb || first != job.p.first || last != job.p.last;
        let mut p = Project {
            version: 1,
            revision: 0,
            first,
            last,
            width: w,
            height: h,
            fps: job.p.fps,
            brief: String::new(),
            source: if proxy {
                Some(dir.join("plate.####.png").to_string_lossy().into_owned())
            } else {
                job.p.source.clone()
            },
            shapes: vec![],
            rasters: vec![],
        };
        let seed = self.seed.as_deref().map(|name| select(job.p, &[name]));
        let guide_id = if trimap.is_some() { "trimap" } else { "seed" };
        if trimap.is_some() || seed.is_some() {
            p.rasters.push(Raster {
                id: guide_id.into(),
                channel: guide_id.into(),
                component: "luma".into(),
                first,
                last,
                source: dir.join("guide.####.png").to_string_lossy().into_owned(),
                enabled: false,
                mode: Mode::Add,
            });
        }
        p.validate()?;
        for f in first..=last {
            if proxy {
                let rgb = media::plate(job.p, f)?;
                let mut patch = imageops::crop_imm(&rgb, x, y, w, h).to_image();
                if self.srgb {
                    for sample in patch.as_mut() {
                        let c = f32::from(*sample) / 255.;
                        let t = if c <= 0.0031308 {
                            12.92 * c
                        } else {
                            1.055 * c.powf(1. / 2.4) - 0.055
                        };
                        *sample = (255. * t).round() as u8;
                    }
                }
                fs::write(
                    dir.join(format!("plate.{f:04}.png")),
                    media::png(&patch, w, h, image::ExtendedColorType::Rgb8)?,
                )?;
            }
            let path = dir.join(format!("guide.{f:04}.png"));
            if let Some(guide) = trimap {
                let src = job.path(guide, f);
                if crop {
                    let img = image::open(&src)?.into_luma8();
                    fusion::save_trimap(
                        &path,
                        &p,
                        &imageops::crop_imm(&img, x, y, w, h).to_image(),
                    )?;
                } else {
                    fs::copy(src, path)?;
                }
            } else if let Some(input) = &seed {
                let full = job.layers(input, f)?.alpha;
                let local: Vec<_> = (y..y + h)
                    .flat_map(|v| {
                        let i = (v * job.p.width + x) as usize;
                        full[i..i + w as usize].iter().copied()
                    })
                    .collect();
                render::gray_png(&path, w, h, &local)?;
            }
        }
        let mut opts = self.options.clone();
        if self.helper == "sam2"
            && let Some(Value::Array(keys)) = opts.get_mut("keyframes")
        {
            keys.retain(|k| {
                k["frame"]
                    .as_i64()
                    .is_some_and(|f| (i64::from(first)..=i64::from(last)).contains(&f))
            });
        }
        if trimap.is_some() {
            opts.insert("trimap".into(), json!("trimap"));
        }
        if seed.is_some() && !opts.contains_key("keyframes") {
            opts.insert("mask".into(), json!("seed"));
        }
        let req = Assist {
            project: dir.join("work.roto"),
            revision: 0,
            helper: self.helper.clone(),
            options: Value::Object(opts),
            id: "estimate".into(),
            channel: "estimate".into(),
        };
        let _owned = helpers::assist(&mut p, &req)?;
        let layer = p.rasters.last().context("missing helper result")?;
        for f in first..=last {
            let local = media::mask(&p, layer, f)?;
            if crop {
                let mut full = vec![0.; (job.p.width * job.p.height) as usize];
                for (v, row) in local.chunks(w as usize).enumerate() {
                    let i = (y as usize + v) * job.p.width as usize + x as usize;
                    full[i..i + row.len()].copy_from_slice(row);
                }
                job.write(out, f, &full)?;
            } else {
                job.write(out, f, &local)?;
            }
        }
        Ok(())
    }
}

impl Helper {
    pub(super) fn check_screen(&self, screen: Option<&str>) -> Result<()> {
        if matches!(self.helper.as_str(), "chroma" | "corridorkey2") {
            let expected = screen.context("screen key requires a confirmed green or blue plan")?;
            if self.helper == "chroma" {
                ensure!(
                    self.options
                        .get("screen")
                        .and_then(Value::as_str)
                        .unwrap_or("green")
                        == expected,
                    "chroma color disagrees with the reviewed backing"
                );
            }
        }
        Ok(())
    }
}
