use super::*;
pub(in crate::refine) struct Review {
    pub(super) profile: Profile,
    pub(in crate::refine) repair: bool,
    pub(super) anchors: Vec<crate::matte_check::Anchor>,
    pub(super) tiles: Vec<[i32; 3]>,
    pub(super) target: String,
    pub(super) guide_only: bool,
    pub(super) progress: Arc<Mutex<String>>,
}

impl Review {
    pub(in crate::refine) fn stage(&self, name: impl Into<String>) {
        *self.progress.lock().unwrap() = name.into();
    }
    pub(in crate::refine) fn run(
        mut self,
        job: &Job,
        output: &Path,
        original: &Value,
    ) -> Result<Value> {
        if self.guide_only {
            return Ok(
                json!({"profile":self.profile,"target":self.target,"guide_only":true,
                "overlay":output.join("pass01_overlay.roto"),
                "next":"Inspect this trimap and tracked selector. Reuse tracked.roto with its base channel and omit selector and tracks."}),
            );
        }
        let mut motion = original["review"]["motion"].clone();
        let mut version = "final";
        let mut trial = Value::Null;
        let mut raw = original["review"]["final_temporal_flags"].clone();
        if self.repair {
            self.stage("validating repair against stabilized alpha");
            job.project("repair.roto", &["repair".into()])?;
            let result = recheck(job)?;
            let repaired = &result["motion"];
            let mut regressed = ["suspect_jitter", "uncertain", "pulse_frames"]
                .iter()
                .any(|k| repaired[k].as_u64() > motion[k].as_u64())
                || result["nonlocal_flags"].as_u64() > result["previous_nonlocal_flags"].as_u64();
            // Compare the extra pass directly with its input. Comparing only to
            // the spatial blend could hide damage behind the first improvement.
            let mut delta = Value::Null;
            if !regressed && result["changed_pixels"] != 0 {
                let comparison=serde_json::from_value::<crate::evidence::Evidence>(json!({
                    "project":job.dir.join("repair.roto"),"reference":job.dir.join("refined.roto"),
                    "first":job.first,"last":job.last,"cuts":job.recipe.cuts,"absent":job.recipe.absent
                }))?.run()?;
                delta = comparison["summary"].clone();
                regressed = delta["after_high"].as_u64() > delta["before_high"].as_u64()
                    || delta["half_contour_changes"] != 0
                    || delta["endpoint_changes"] != 0;
            }
            let accept = !regressed
                && result["changed_pixels"] != 0
                && delta["strong_pixels"].as_u64().unwrap_or(0) > 0;
            if accept {
                version = "repair";
                motion = repaired.clone();
                raw = result["temporal_flags"].clone();
            }
            trial = json!({"accepted":accept,"regressed":regressed,"comparison":delta,"project":output.join("repair.roto"),
                "report":output.join("repair.jsonl"),"result":result});
        }
        job.project("delivery.roto", &[version.into()])?;
        // Use the same final holdouts on both sides of the comparison.
        let prior = if job.recipe.composite.is_empty() {
            "finished"
        } else {
            job.section("baseline")?;
            let channels = job
                .recipe
                .composite
                .iter()
                .map(|c| c.channel.as_str())
                .collect::<Vec<_>>();
            let source = select(job.p, &channels);
            for f in job.first..=job.last {
                let mut a = job.read("finished", f)?;
                if !job.absent(f) {
                    let layers = job.layers(&source, f)?;
                    for c in &job.recipe.composite {
                        let b = layers.plane(&c.channel)?;
                        for (v, &other) in a.iter_mut().zip(b) {
                            *v = c.op.combine(*v, other);
                        }
                    }
                }
                job.write("baseline", f, &a)?;
            }
            "baseline"
        };
        job.project("before.roto", &[prior.into()])?;
        self.stage("comparing against independent plate motion");
        let delivery = job.dir.join("delivery.roto");
        for key in ["first_review", "first_pulses"] {
            for event in motion[key].as_array().into_iter().flatten() {
                let [x, y]: [i32; 2] = serde_json::from_value(event["tile_origin"].clone())?;
                let offset = if key == "first_pulses" { 4 } else { 0 };
                let point = [
                    event["frame"].as_i64().unwrap() as i32,
                    (x - offset).max(0),
                    (y - offset).max(0),
                ];
                if self.tiles.len() < 128 && !self.tiles.contains(&point) {
                    self.tiles.push(point);
                }
            }
        }
        let audit = serde_json::from_value::<crate::evidence::Evidence>(json!({
            "project":delivery,"reference":job.dir.join("before.roto"),
            "first":job.first,"last":job.last,"tiles":self.tiles,
            "cuts":job.recipe.cuts,"absent":job.recipe.absent
        }))?
        .run()?;
        fs::write(
            job.dir.join("evidence.json"),
            serde_json::to_vec_pretty(&audit)?,
        )?;
        self.stage("checking matte topology");
        let check = serde_json::from_value::<crate::matte_check::Check>(json!({
            "project":delivery,"first":job.first,"last":job.last,"anchors":self.anchors,"compact":true,"shutter":0
        }))?
        .run()?;
        fs::write(
            job.dir.join("matte-check.json"),
            serde_json::to_vec_pretty(&check)?,
        )?;
        let mut warnings = vec![];
        if check["anchors"]["failed"].as_u64().unwrap_or(0) > 0 {
            warnings.push("anchor_mismatch");
        }
        if original["selection"]["unexpected_empty"] != 0 {
            warnings.push("selection_dropout");
        }
        for (key, reason) in [
            ("weak_guide_count", "weak_guide"),
            ("fallback_count", "estimate_fallback"),
        ] {
            if original["passes"]
                .as_array()
                .unwrap()
                .iter()
                .any(|pass| pass[key] != 0)
            {
                warnings.push(reason);
            }
        }
        if raw != 0 {
            warnings.push("raw_temporal_flags");
        }
        let temporal_range = job.last - job.first >= 2;
        if temporal_range && motion["checked_windows"].as_u64().unwrap_or(0) == 0 {
            warnings.push("no_motion_windows");
        }
        for key in ["suspect_jitter", "uncertain", "pulse_frames"] {
            if motion[key].as_u64().unwrap_or(0) > 0 {
                warnings.push(key);
            }
        }
        let summary = &audit["summary"];
        if summary["after_high"].as_u64() > summary["before_high"].as_u64() {
            warnings.push("more_large_deviations");
        }
        if summary["half_contour_changes"].as_u64().unwrap_or(0) > 0 {
            warnings.push("contour_changes");
        }
        if summary["endpoint_changes"].as_u64().unwrap_or(0) > 0 {
            warnings.push("endpoint_changes");
        }
        if temporal_range && summary["matched_pixels"].as_u64().unwrap_or(0) == 0 {
            warnings.push("no_matched_samples");
        }
        let probes=audit["tiles"].as_array().into_iter().flatten().map(|event| {
            let tile=&event["tile"];
            json!({"frame":event["frame"],"origin":event["tile_origin"],"skipped":event["skipped"],
                "coverage":tile["coverage"],"four_neighbor_pixels":tile["four_neighbor_pixels"],
                "before_high":tile["before_high"],"after_high":tile["after_high"]})
        }).collect::<Vec<_>>();
        if probes
            .iter()
            .any(|t| t["four_neighbor_pixels"].as_u64().unwrap_or(0) == 0)
        {
            warnings.push("incomplete_tile_support");
        }
        let mut centers = vec![];
        for [f, x, y] in self.tiles {
            centers.push([
                f,
                (x + 8).min(job.p.width as i32 - 1),
                (y + 8).min(job.p.height as i32 - 1),
            ]);
        }
        let reblend = if matches!(job.recipe.passes.get(1),Some(Pass::Estimate{inference,..})
            if inference.rect(job.p)==[0,0,job.p.width,job.p.height])
        {
            Some(save_mix(job, output, self.repair)?)
        } else {
            None
        };
        Ok(
            json!({"profile":self.profile,"target":self.target,"guide_only":false,
            "reblend":reblend,
            "candidate":output.join("delivery.roto"),"channel":version,
            "candidate_source":output.join(version).join("matte.####.png"),"component":"luma",
            "before":output.join("before.roto"),"repair":trial,
            "motion":motion,"temporal_flags":raw,"warnings":warnings,
            "evidence":summary,"probes":probes,"tile_report":output.join("evidence.json"),"review_centers":centers,
            "anchors":check["anchors"],"temporal_range":temporal_range,"matte_check":check["channels"]["alpha"],"matte_report":output.join("matte-check.json"),
            "next":"Inspect the candidate, including uncertain events and low support, on black and white. Use review_gif with before as reference. Render the returned range with verify=true after review."}),
        )
    }
}

// Re-read the actual PNG16s after pinned frames and interval boundaries have
// been restored. Do not select a repair on the basis of its own prediction.
fn recheck(job: &Job) -> Result<Value> {
    use crate::{motion_qc, temporal::Scan};
    let mut log = BufWriter::new(File::create(job.dir.join("repair.jsonl"))?);
    let mut summary = timeline::MotionSummary::default();
    let mut changed = 0usize;
    let mut raw = 0u64;
    let mut other = [0u64; 2];
    let mut first = job.first;
    while first <= job.last {
        let absent = job.absent(first);
        let mut last = first;
        while last < job.last
            && !job.recipe.cuts.contains(&(last + 1))
            && job.absent(last + 1) == absent
        {
            last += 1;
        }
        if !absent && last - first >= 2 {
            let mut review = motion_qc::Review::new(job.p, first, last, None, None, false)?;
            let mut previous = Scan::default();
            let mut scan = Scan::default();
            for f in first..=last {
                let plane = job.read("repair", f)?;
                let old = job.read("final", f)?;
                let protected = f == first || f == last || job.recipe.pins.contains(&f);
                for (&a, &b) in old.iter().zip(&plane) {
                    if a != b {
                        ensure!(
                            !protected && (a >= 0.5) == (b >= 0.5),
                            "QC repair changed a protected sample on frame {f}"
                        );
                        changed += 1;
                    }
                }
                previous.push(f, job.p.width as usize, &old);
                let area = scan.push(f, job.p.width as usize, &plane);
                review.push(f, media::plate(job.p, f)?, &plane, area, scan.peak())?;
            }
            let r = review.finish()?;
            summary.add(&r);
            let qc = scan.finish();
            raw += qc["temporal"]["flag_count"].as_u64().unwrap();
            for (counter, rep) in other.iter_mut().zip([previous.finish(), qc.clone()]) {
                *counter += rep["nonlocal_flags"].as_u64().unwrap();
            }
            writeln!(
                log,
                "{}",
                json!({"first":first,"last":last,"motion":r,"qc":qc})
            )?;
        }
        first = last + 1;
    }
    log.flush()?;
    Ok(
        json!({"motion":summary,"temporal_flags":raw,"changed_pixels":changed,
        "previous_nonlocal_flags":other[0],"nonlocal_flags":other[1]}),
    )
}

// Retune the original full-resolution votes without re-running inference.
// Keep every editable control, even on a partial test of a longer movie.
fn save_mix(job: &Job, output: &Path, repair: bool) -> Result<Value> {
    let mut p: Project = serde_json::from_slice(&fs::read(job.dir.join("tracked.roto"))?)?;
    let mut add = |name: &str, stage: &str| {
        let mut key = name.to_owned();
        let channels = p.channels();
        for i in 1.. {
            if !channels.contains(&key)
                && !p.shapes.iter().any(|s| s.id == key)
                && !p.rasters.iter().any(|r| r.id == key)
            {
                break;
            }
            key = format!("{name}_{i}");
        }
        p.rasters.push(Raster {
            id: key.clone(),
            channel: key.clone(),
            ..job.raster(stage, true)
        });
        key
    };
    let base = add("spatial_alpha", "pass01");
    let detail = add("detail_alpha", "pass02_estimate");
    p.validate()?;
    fs::write(job.dir.join("mix.roto"), serde_json::to_vec_pretty(&p)?)?;
    let band = job.recipe.passes[1].band().unwrap();
    Ok(
        json!({"project":output.join("mix.roto"),"revision":0,"first":job.first,"last":job.last,
        "base":base,"settings":{"reblend":true,"repair":repair,"detail_channel":detail,"amount":band.amount,
        "confidence":band.confidence,"adaptive":band.isolation_radius>0,"detail_band":[band.erode,band.dilate],
        "strength":job.recipe.stabilize.as_ref().map(|s|json!(s)["strength"].clone()).unwrap_or(json!(0.)),
        "pins":job.recipe.pins,"composite":job.recipe.composite,"samples":job.recipe.samples,"shutter":job.recipe.shutter}}),
    )
}
