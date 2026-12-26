use super::*;
use image::RgbImage;
use rayon::prelude::*;
use std::collections::BTreeMap;

#[derive(Debug, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Band {
    erode: u16,
    dilate: u16,
    /// Sigma in plate pixels before trimap construction, not output feather.
    pre_blur: f32,
    /// Optional RGB diagnostic opacity. Zero skips the overlay.
    overlay: f32,
    /// Paint extra unknown areas in this named channel.
    unknown: Option<String>,
    /// Restrict additional unknowns to the outside of the selector.
    outside_only: bool,
    core: Option<String>,
    background: Option<String>,
    support: Option<String>,
    confidence: Option<String>,
    /// Blend weight, multiplied by confidence and support.
    amount: f32,
    /// Maximum adjustment based on a local RGB foreground/background fit.
    color_refine: f32,
}
impl Default for Band {
    fn default() -> Self {
        Self {
            erode: 8,
            dilate: 16,
            pre_blur: 0.,
            overlay: 0.,
            unknown: None,
            outside_only: false,
            core: None,
            background: None,
            support: None,
            confidence: None,
            amount: 1.,
            color_refine: 0.,
        }
    }
}
type Channels = BTreeMap<String, Vec<f32>>;

struct Guide {
    labels: Vec<u8>,
    trust: Vec<f32>,
}
// Model output is zero-padded back into plate space. Test for lost foreground,
// missing trimap labels and disagreement only in the area the model saw.
fn window<T>(
    data: &[T],
    width: usize,
    region: Option<[u32; 4]>,
) -> impl Iterator<Item = &T> + Clone {
    let [x, y, w, h] = region.unwrap_or([0, 0, width as u32, (data.len() / width) as u32]);
    data.chunks_exact(width)
        .skip(y as usize)
        .take(h as usize)
        .flat_map(move |row| &row[x as usize..(x + w) as usize])
}

fn inside(region: [u32; 4], width: usize, i: usize) -> bool {
    let [x, y, w, h] = region;
    (x..x + w).contains(&((i % width) as u32)) && (y..y + h).contains(&((i / width) as u32))
}

impl Band {
    pub(super) fn check(&self) -> Result<()> {
        ensure!(
            self.erode <= 512 && self.dilate <= 512,
            "erode and dilate must be 0..512"
        );
        ensure!(
            (0.0..=16.).contains(&self.pre_blur),
            "pre_blur must be 0..16"
        );
        ensure!((0.0..=1.).contains(&self.overlay), "overlay must be 0..1");
        ensure!(
            (0.0..=1.).contains(&self.amount) && (0.0..=0.5).contains(&self.color_refine),
            "amount must be 0..1 and color_refine 0..0.5"
        );
        ensure!(
            !self.outside_only || self.unknown.is_some(),
            "outside_only requires unknown"
        );
        ensure!(
            self.channels().collect::<BTreeSet<_>>().len() == self.channels().count(),
            "use separate channels for trimap controls"
        );
        Ok(())
    }
    pub(super) fn channels(&self) -> impl Iterator<Item = &str> {
        [
            &self.unknown,
            &self.core,
            &self.background,
            &self.confidence,
            &self.support,
        ]
        .into_iter()
        .filter_map(|s| s.as_deref())
    }
    fn guide(
        &self,
        base: &[f32],
        width: usize,
        plate: Option<&RgbImage>,
        controls: &Channels,
    ) -> Guide {
        let blurred;
        let edge = if self.pre_blur > 0. {
            blurred = Finish {
                feather: self.pre_blur,
                ..Finish::default()
            }
            .run(plate.unwrap(), base);
            &blurred[..]
        } else {
            base
        };
        let mut labels: Vec<_> = edge.iter().map(|&a| fusion::class(a)).collect();
        let dist = fusion::distances(&labels, width);
        let mut trust = vec![0.; base.len()];
        let get = |key: &Option<String>| key.as_ref().map(|k| &controls[k]);
        let unknown = get(&self.unknown);
        let core = get(&self.core);
        let bg = get(&self.background);
        labels
            .par_iter_mut()
            .zip(trust.par_iter_mut())
            .enumerate()
            .for_each(|(i, (l, t))| {
                *t = fusion::weight(*l, dist[i], self.erode, self.dilate);
                if unknown.is_some_and(|p| p[i] > 0.) && (!self.outside_only || base[i] < 0.5) {
                    *t = 1.;
                }
                let keep = core.map_or(0., |p| p[i]);
                let cut = bg.map_or(0., |p| p[i]);
                *l = if cut == 1. {
                    0
                } else if keep == 1. && cut == 0. {
                    255
                } else if *t > 0. || keep > 0. || cut > 0. {
                    128
                } else {
                    *l
                };
            });
        Guide { labels, trust }
    }

    fn mix(
        &self,
        base: &[f32],
        detail: &[f32],
        controls: &Channels,
        guide: Guide,
        rgb: Option<&RgbImage>,
        region: Option<[u32; 4]>,
    ) -> (Vec<f32>, bool) {
        let width = rgb.map_or(base.len(), |p| p.width() as usize);
        let area = window(base, width, region);
        let estimate = window(detail, width, region);
        let lost = area.clone().all(|&a| a == 0.)
            || estimate.clone().all(|&v| v == 0.)
            || (estimate.clone().all(|&v| v == 1.) && area.clone().any(|&a| a < 1.));
        let get = |key: &Option<String>| key.as_ref().map(|k| &controls[k]);
        let support = get(&self.support);
        let confidence = get(&self.confidence);
        let core = get(&self.core);
        let background = get(&self.background);
        let evidence = rgb
            .filter(|_| self.color_refine > 0.)
            .map(|image| fusion::Evidence {
                image,
                base,
                detail,
            });
        let mut out = guide.trust;
        out.par_iter_mut().enumerate().for_each(|(i, o)| {
            let a = base[i];
            let mut d = detail[i];
            let mut t = if lost { 0. } else { *o * self.amount };
            if region.is_some_and(|r| !inside(r, width, i)) {
                t = 0.;
            }
            if let Some(c) = confidence {
                t *= c[i];
            }
            if let Some(s) = support {
                let oppose = (s[i] - d).abs() - (s[i] - a).abs();
                t *= 1. - fusion::smooth((oppose - 0.25) / 0.5);
            }
            if t > 0.
                && (a - d).abs() > 0.01
                && let Some(fit) = evidence.as_ref().and_then(|e| e.estimate(i))
            {
                d += (fit - d).clamp(-self.color_refine, self.color_refine);
            }
            let value = a + t * (d - a);
            *o = value.max(core.map_or(0., |c| c[i])) * (1. - background.map_or(0., |b| b[i]));
        });
        (out, lost)
    }
}

impl Pass {
    pub(super) fn band(&self) -> Option<&Band> {
        match self {
            Self::Trimap { band }
            | Self::Native { band, .. }
            | Self::Detail { band, .. }
            | Self::Model { band, .. } => Some(band),
            _ => None,
        }
    }
    pub(super) fn run(
        &self,
        job: &Job,
        input: &str,
        name: &str,
        stages: &mut Vec<String>,
        log: &mut impl Write,
    ) -> Result<Value> {
        let start = Instant::now();
        job.section(name)?;
        let guide_name = format!("{name}_trimap");
        let model_name = format!("{name}_estimate");
        let difference = format!("{name}_delta");
        let overlay_name = format!("{name}_overlay");
        let band = self.band();
        let inspect_only = matches!(self, Self::Trimap { .. });
        let overlay = band.is_some_and(|b| b.overlay > 0.);
        if overlay {
            job.section(&overlay_name)?;
            let p = Project {
                first: job.first,
                last: job.last,
                revision: 0,
                source: Some(format!("{overlay_name}/matte.####.png")),
                brief: "Trimap overlay. White contour, green inside, cyan outside, magenta paint."
                    .into(),
                rasters: vec![],
                shapes: vec![],
                ..job.p.clone()
            };
            p.validate()?;
            fs::write(
                job.dir.join(format!("{overlay_name}.roto")),
                serde_json::to_vec_pretty(&p)?,
            )?;
        }
        let mut names: Vec<_> = band.iter().flat_map(|b| b.channels()).collect();
        if let Self::Detail { channel, .. } = self {
            names.push(channel);
        }
        let inputs = select(job.p, &names);
        let width = job.p.width as usize;
        if band.is_some() {
            for channel in [&guide_name, &difference]
                .into_iter()
                .take(if inspect_only { 1 } else { 2 })
            {
                job.section(channel)?;
                stages.push(channel.clone());
            }
        }
        let read_controls = |f| -> Result<Channels> {
            if names.is_empty() {
                Ok(Channels::new())
            } else {
                Ok(job.layers(&inputs, f)?.channels)
            }
        };
        let mut region = None;
        // A video helper consumes the entire trimap sequence in one call.
        // Recreate the per-pixel trust ramp later rather than caching it in RAM.
        if let Self::Model { inference, band } = self {
            job.section(&model_name)?;
            stages.push(model_name.clone());
            region = Some(inference.rect(job.p));
            for f in job.first..=job.last {
                let base = job.read(input, f)?;
                let plate = (band.pre_blur > 0.)
                    .then(|| media::plate(job.p, f))
                    .transpose()?;
                let guide = band.guide(&base, width, plate.as_ref(), &read_controls(f)?);
                fusion::save_trimap(&job.path(&guide_name, f), job.p, &guide.labels)?;
            }
            inference.run(job, &model_name, Some(&guide_name))?;
        }
        let mut lost_count = 0usize;
        let mut lost_frames = Vec::new();
        let mut unknown_total = 0usize;
        let mut weak_count = 0usize;
        let mut weak_frames = Vec::new();
        let mut peak = None;
        let mode = match self {
            Self::Raw => "raw",
            Self::Hard => "hard",
            Self::Trimap { .. } => "trimap",
            Self::Guided { .. } => "guided",
            Self::Native { .. } => "native",
            Self::Detail { .. } => "detail",
            Self::Model { .. } => "model",
        };
        for f in job.first..=job.last {
            let mut out = if let Some(band) = band {
                let base = job.read(input, f)?;
                let layers = read_controls(f)?;
                let plate = (band.pre_blur > 0.
                    || overlay
                    || band.color_refine > 0.
                    || matches!(self, Self::Model { .. } | Self::Native { .. }))
                .then(|| media::plate(job.p, f))
                .transpose()?;
                let guide = band.guide(&base, width, plate.as_ref(), &layers);
                if region.is_none() {
                    fusion::save_trimap(&job.path(&guide_name, f), job.p, &guide.labels)?;
                }
                if overlay {
                    let mut paint = band.unknown.as_ref().map(|k| layers[k].clone());
                    if band.outside_only
                        && let Some(p) = paint.as_mut()
                    {
                        for (v, a) in p.iter_mut().zip(&base) {
                            if *a >= 0.5 {
                                *v = 0.;
                            }
                        }
                    }
                    overlay::write(
                        &job.path(&overlay_name, f),
                        plate.as_ref().unwrap(),
                        &base,
                        &guide.labels,
                        paint.as_deref(),
                        band.overlay,
                    )?;
                }
                let (unknown, fg, bg) = window(&guide.labels, width, region)
                    .fold((0usize, false, false), |(n, fg, bg), &v| {
                        (n + usize::from(v == 128), fg || v == 255, bg || v == 0)
                    });
                let weak_guide = !job.absent(f) && unknown > 0 && (!fg || !bg);
                if weak_guide {
                    weak_count += 1;
                    if weak_frames.len() < 32 {
                        weak_frames.push(f);
                    }
                }
                unknown_total += unknown;
                if inspect_only {
                    writeln!(
                        log,
                        "{}",
                        json!({"stage":name,"frame":f,"unknown":unknown,"weak_guide":weak_guide})
                    )?;
                    job.write(name, f, &base)?;
                    continue;
                }
                let estimated;
                let detail = match self {
                    Self::Model { .. } => {
                        estimated = job.read(&model_name, f)?;
                        &estimated
                    }
                    Self::Native { smooth, .. } => {
                        let binary: Vec<f32> = if input == "prepared" {
                            job.read("hard", f)?
                        } else {
                            base.iter()
                                .map(|&v| if v >= 0.5 { 1. } else { 0. })
                                .collect()
                        };
                        estimated = smooth.run(plate.as_ref().unwrap(), &binary);
                        &estimated
                    }
                    Self::Detail { channel, .. } => &layers[channel],
                    _ => unreachable!(),
                };
                let (out, lost) = band.mix(&base, detail, &layers, guide, plate.as_ref(), region);
                let fallback = lost && !job.absent(f);
                if fallback {
                    lost_count += 1;
                    if lost_frames.len() < 32 {
                        lost_frames.push(f);
                    }
                }
                let absent = job.absent(f);
                let delta = base
                    .iter()
                    .zip(detail)
                    .enumerate()
                    .map(|(i, (&a, &b))| {
                        if region.is_some_and(|r| !inside(r, width, i)) || absent {
                            0.
                        } else {
                            (a - b).abs()
                        }
                    })
                    .collect::<Vec<_>>();
                let tile = fusion::largest_dispute(&delta, width);
                if let Some((crop, n)) = tile
                    && peak.is_none_or(|(_, _, count)| n > count)
                {
                    peak = Some((f, crop, n));
                }
                job.write(&difference, f, &delta)?;
                writeln!(
                    log,
                    "{}",
                    json!({"stage":name,"frame":f,"unknown":unknown,"weak_guide":weak_guide,
                    "fallback":fallback,"disagreement":tile})
                )?;
                out
            } else {
                match self {
                    Self::Raw => job.read("raw", f)?,
                    Self::Hard => job.read("hard", f)?,
                    Self::Guided { smooth } => {
                        smooth.run(&media::plate(job.p, f)?, &job.read("hard", f)?)
                    }
                    _ => unreachable!(),
                }
            };
            if job.absent(f) {
                out.fill(0.);
            }
            job.write(name, f, &out)?;
        }
        let mut record = json!({"name":name,"mode":mode,"band":band,"unknown_pixels":unknown_total,
            "fallback_count":lost_count,"first_fallbacks":lost_frames,"region":region,
            "weak_guide_count":weak_count,"first_weak_guides":weak_frames,
            "peak_disagreement":peak.map(|(frame,crop,n)|json!({"frame":frame,"crop":crop,"pixels":n})),
            "elapsed_ms":start.elapsed().as_millis()});
        if overlay {
            record["overlay_project"] = json!(format!("{overlay_name}.roto"));
        }
        match self {
            Self::Model { inference, .. } => record["helper"] = json!(inference.helper),
            Self::Detail { channel, .. } => record["channel"] = json!(channel),
            Self::Native { smooth, .. } | Self::Guided { smooth } => {
                record["smooth"] = json!(smooth)
            }
            _ => {}
        }
        Ok(record)
    }
}
