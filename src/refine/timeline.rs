use super::*;
use crate::temporal::Scan;
use image::RgbImage;
use rayon::prelude::*;

// Keep MCP replies small even when there are thousands of cuts. The frame
// log retains the full per-segment report from the standalone QC engine.
#[derive(Default, Serialize)]
pub(super) struct MotionSummary {
    checked_windows: u64,
    plate_motion: u64,
    suspect_jitter: u64,
    uncertain: u64,
    pulse_frames: u64,
    first_review: Vec<Value>,
    first_pulses: Vec<Value>,
}

impl MotionSummary {
    pub(super) fn add(&mut self, r: &Value) {
        self.checked_windows += r["checked_windows"].as_u64().unwrap_or_default();
        self.plate_motion += r["plate_motion"].as_u64().unwrap_or_default();
        self.suspect_jitter += r["suspect_jitter"].as_u64().unwrap_or_default();
        self.uncertain += r["uncertain"].as_u64().unwrap_or_default();
        self.pulse_frames += r["pulses"]["frames"].as_u64().unwrap_or_default();
        for (dst, src) in [
            (&mut self.first_review, &r["first_events"]),
            (&mut self.first_pulses, &r["pulses"]["first"]),
        ] {
            if let Some(events) = src.as_array() {
                dst.extend(
                    events
                        .iter()
                        .filter(|v| v["classification"] != "plate_motion")
                        .take(8 - dst.len())
                        .cloned(),
                );
            }
        }
    }
}

struct Frame {
    plate: RgbImage,
    alpha: Vec<f32>,
    finish: Finish,
}
impl Frame {
    fn pair(&self) -> (&RgbImage, &[f32]) {
        (&self.plate, &self.alpha)
    }
}

impl Job<'_> {
    fn post(&self, name: &str, f: i32) -> Result<Frame> {
        let plate = media::plate(self.p, f)?;
        let finish = self
            .recipe
            .finish
            .at(self.first, &self.recipe.finish_keys, f);
        let mut alpha = finish.run(&plate, &self.read(name, f)?);
        if self.absent(f) {
            alpha.fill(0.);
        }
        self.write("finished", f, &alpha)?;
        Ok(Frame {
            plate,
            alpha,
            finish,
        })
    }

    pub(super) fn finish(
        &self,
        name: &str,
        stages: &mut Vec<String>,
        log: &mut impl Write,
        repair: bool,
    ) -> Result<Value> {
        for key in ["finished", "stable", "correction", "final"] {
            self.section(key)?;
            stages.push(key.into());
        }
        if repair {
            self.section("repair")?;
        }
        let targets = self
            .recipe
            .composite
            .iter()
            .map(|c| c.channel.as_str())
            .collect::<Vec<_>>();
        let layers = select(self.p, &targets);
        let mut prev: Option<Frame> = None;
        let mut center = self.post(name, self.first)?;
        let mut before = Scan::default();
        let mut after = Scan::default();
        let mut changed = 0usize;
        let mut changed_frames = 0usize;
        let mut contours = 0usize;
        let mut peak = None;
        let width = self.p.width as usize;
        let mut skipped = std::collections::BTreeMap::<String, u64>::new();
        let causal = self
            .recipe
            .stabilize
            .as_ref()
            .is_some_and(|s| !s.symmetric());
        let mut segments = Vec::new();
        let mut segment_start = self.first;
        let mut boundaries = self.recipe.cuts.clone();
        boundaries.insert(self.last + 1);
        for &[start, end] in &self.recipe.absent {
            boundaries.extend([start, end + 1]);
        }
        let mut segment_end = self.first;
        let mut motion = None;
        let mut summary = MotionSummary::default();
        let mut flags = [0u64; 2];
        for f in self.first..=self.last {
            let next = if f < self.last {
                Some(self.post(name, f + 1)?)
            } else {
                None
            };
            let absent = self.absent(f);
            if f == segment_start {
                segment_end = *boundaries.range(f + 1..).next().unwrap() - 1;
                if self.recipe.motion_aware && !absent && segment_end - f >= 2 {
                    motion = Some(crate::motion_qc::Review::new(
                        self.p,
                        f,
                        segment_end,
                        repair.then(|| self.dir.join("segment")).as_deref(),
                        None,
                        false,
                    )?);
                }
            }
            let pinned = self.recipe.pins.contains(&f);
            let cut = self.recipe.cuts.contains(&f);
            if cut || absent {
                prev = None;
            }
            let right = next
                .as_ref()
                .filter(|_| !self.recipe.cuts.contains(&(f + 1)) && !self.absent(f + 1));
            let (mut stable, stats) = match &self.recipe.stabilize {
                Some(filter) if !pinned && !absent => filter.run(
                    center.pair(),
                    prev.as_ref().map(Frame::pair),
                    right.map(Frame::pair),
                )?,
                _ => (
                    center.alpha.clone(),
                    json!({"skipped":if absent{"absent"}else if pinned{"pinned"}else{"disabled"}}),
                ),
            };
            if let Some(reason) = stats["skipped"].as_str() {
                *skipped.entry(reason.into()).or_default() += 1;
            }
            self.write("stable", f, &stable)?;
            let mut delta = vec![0.; stable.len()];
            let (pixels, crossings) = delta
                .par_iter_mut()
                .enumerate()
                .fold(
                    || (0usize, 0usize),
                    |(count, edges), (i, d)| {
                        let a = (center.alpha[i] * 65535.).round();
                        let b = (stable[i] * 65535.).round();
                        *d = (a - b).abs() / 65535.;
                        (
                            count + usize::from(a != b),
                            edges + usize::from((a >= 32768.) != (b >= 32768.)),
                        )
                    },
                )
                .reduce(|| (0, 0), |(a, b), (c, d)| (a + c, b + d));
            self.write("correction", f, &delta)?;
            drop(delta);
            if pixels > 0 {
                changed += pixels;
                changed_frames += 1;
                if peak.is_none_or(|(_, n)| pixels > n) {
                    peak = Some((f, pixels));
                }
            }
            contours += crossings;
            let area_before = before.push(f, width, &center.alpha);
            // The feedback loop never includes final artist corrections.
            if causal {
                center.alpha.clone_from(&stable);
            }
            if !absent && !targets.is_empty() {
                let frame = self.layers(&layers, f)?;
                for c in &self.recipe.composite {
                    let other = frame.plane(&c.channel)?;
                    stable
                        .par_iter_mut()
                        .zip(other)
                        .for_each(|(a, &b)| *a = c.op.combine(*a, b));
                }
            }
            // QC sees the delivered PNG16 values, including after compositing.
            stable
                .par_iter_mut()
                .for_each(|a| *a = (*a * 65535.).round() / 65535.);
            self.write("final", f, &stable)?;
            let area_after = after.push(f, width, &stable);
            if let Some(review) = &mut motion {
                review.push(f, center.plate.clone(), &stable, area_after, after.peak())?;
            }
            let mut record = json!({"stage":"final","frame":f,"absent":absent,"pin":pinned,"cut":cut,
                "finished_area":area_before,"final_area":area_after,"changed_pixels":pixels,"contour_changes":crossings,
                "stabilization":stats});
            if !self.recipe.finish_keys.is_empty() {
                record["finish"] = json!(center.finish);
            }
            writeln!(log, "{record}")?;
            if f == segment_end {
                let a = std::mem::take(&mut before).finish();
                let b = std::mem::take(&mut after).finish();
                flags[0] += a["temporal"]["flag_count"].as_u64().unwrap_or_default();
                flags[1] += b["temporal"]["flag_count"].as_u64().unwrap_or_default();
                let record = json!({"stage":"qc","first":segment_start,"last":f,
                    "finished":a["temporal"],"final":b["temporal"]});
                writeln!(log, "{record}")?;
                let measured = motion.is_some();
                if let Some(check) = motion.take() {
                    let mut r = check.finish()?;
                    if repair {
                        // The working segment is private and disappears before publication.
                        r["repair"].as_object_mut().unwrap().remove("source");
                        r["repair"].as_object_mut().unwrap().remove("output");
                    }
                    summary.add(&r);
                    writeln!(
                        log,
                        "{}",
                        json!({"stage":"motion","first":segment_start,"last":f,"result":r})
                    )?;
                }
                if repair {
                    for n in segment_start..=f {
                        let dest = self.path("repair", n);
                        if measured && !self.recipe.pins.contains(&n) {
                            std::fs::rename(self.path("segment", n), dest)?;
                        } else {
                            std::fs::copy(self.path("final", n), dest)?;
                        }
                    }
                    if measured {
                        std::fs::remove_dir_all(self.dir.join("segment"))?;
                    }
                }
                if segments.len() < 8 {
                    segments.push(record);
                }
                segment_start = f + 1;
            }
            prev = (!absent).then_some(center);
            if let Some(next) = next {
                center = next;
            } else {
                break;
            }
        }
        Ok(
            json!({"changed_frames":changed_frames,"changed_pixels":changed,"contour_changes":contours,
            "peak_correction":peak.map(|(f,n)|json!({"frame":f,"pixels":n})),
            "skipped":skipped,"finished_temporal_flags":flags[0],"final_temporal_flags":flags[1],
            "first_segments":segments,"motion":self.recipe.motion_aware.then_some(summary)}),
        )
    }
}
