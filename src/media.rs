use crate::{model::*, store::resolve};
use anyhow::{Context, Result, bail, ensure};
use image::{ImageDecoder, ImageEncoder, RgbImage};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    process::Command,
};

pub fn pattern(source: &str, frame: i32) -> Result<PathBuf> {
    let p = Path::new(source);
    let name = p
        .file_name()
        .and_then(|v| v.to_str())
        .context("invalid filename")?;
    let mut s = name.to_owned();
    if let Some(start) = name.find('#') {
        let width = name[start..].chars().take_while(|c| *c == '#').count();
        ensure!(width <= 12, "too many #");
        s.replace_range(start..start + width, &format!("{frame:0width$}"));
    } else if let Some(start) = name.find('%') {
        let end = name[start..]
            .find('d')
            .context("use %04d or #### for sequence padding")?
            + start;
        let width = name[start + 1..end]
            .parse::<usize>()
            .or_else(|e| if end == start + 1 { Ok(0) } else { Err(e) })?;
        ensure!(width <= 12, "invalid padding");
        s.replace_range(start..=end, &format!("{frame:0width$}"));
    }
    resolve(&p.with_file_name(s))
}
pub(crate) fn movie(p: &Path) -> bool {
    matches!(
        p.extension()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "mov" | "mp4" | "avi" | "mkv" | "mxf" | "webm" | "m4v" | "mpg" | "mpeg" | "mts"
    )
}
fn ffmpeg(tool: &str, p: &Path) -> Command {
    let mut cmd = Command::new(tool);
    cmd.args([
        "-v",
        "error",
        "-protocol_whitelist",
        "file,pipe",
        "-format_whitelist",
        "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mxf,avi,mpeg,mpegts,image2,dpx_pipe,exr_pipe",
    ]);
    // Pin each supported container so a playlist cannot trigger nested reads.
    if movie(p) {
        let ext = p.extension().unwrap().to_string_lossy().to_lowercase();
        cmd.args([
            "-f",
            match ext.as_str() {
                "webm" | "mkv" => "matroska",
                "mxf" => "mxf",
                "avi" => "avi",
                "mpg" | "mpeg" => "mpeg",
                "mts" => "mpegts",
                _ => "mov",
            },
        ]);
    }
    cmd
}
fn probe_stream(p: &Path) -> Result<Value> {
    let out = ffmpeg("ffprobe", p)
        .args([
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,avg_frame_rate,duration,color_space,color_transfer,color_primaries:format=duration",
            "-of",
            "json",
            "-i",
        ])
        .arg(p)
        .output()
        .context("install ffprobe for movies and DPX")?;
    ensure!(
        out.status.success(),
        "ffprobe: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    Ok(serde_json::from_slice(&out.stdout)?)
}

fn managed_stream(stream: &Value) -> bool {
    let tag = |key: &str| stream[key].as_str().unwrap_or("unknown");
    !matches!(tag("color_transfer"), "bt709" | "unknown" | "unspecified")
        || !matches!(tag("color_primaries"), "bt709" | "unknown" | "unspecified")
        || !matches!(
            tag("color_space"),
            "bt709" | "gbr" | "rgb" | "unknown" | "unspecified"
        )
}

// Inspect only the bounded PNG header. The model worker interprets the tags.
// PNG's sRGB, cICP and cHRM chunks need not be accompanied by ICC data.
fn tagged_png(path: &Path) -> Result<bool> {
    use std::io::{BufReader, Read, Seek, SeekFrom};
    let mut reader = BufReader::new(std::fs::File::open(path)?);
    let mut buf = [0; 8];
    reader.read_exact(&mut buf)?;
    ensure!(buf == *b"\x89PNG\r\n\x1a\n", "invalid PNG signature");
    for _ in 0..1024 {
        reader.read_exact(&mut buf)?;
        match &buf[4..] {
            b"IDAT" | b"IEND" => return Ok(false),
            b"sRGB" | b"cICP" | b"cHRM" | b"gAMA" | b"iCCP" | b"eXIf" => return Ok(true),
            _ => {
                let len = u32::from_be_bytes(buf[..4].try_into().unwrap());
                reader.seek(SeekFrom::Current(i64::from(len) + 4))?;
            }
        }
    }
    // Let the managed reader decide on an unusually long header.
    Ok(true)
}

/// Keep ordinary untagged display media usable without an OCIO installation.
/// A managed source must reach the worker before any RGB8 decoding.
pub(crate) fn needs_proxy(path: &Path) -> Result<bool> {
    ensure!(path.is_file(), "missing plate {}", path.display());
    if movie(path) {
        return Ok(managed_stream(&probe_stream(path)?["streams"][0]));
    }
    let ext = path
        .extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_ascii_lowercase();
    match ext.as_str() {
        "exr" | "dpx" => Ok(true),
        "png" => tagged_png(path),
        "jpg" | "jpeg" | "tif" | "tiff" | "webp" => {
            let Ok(mut decoder) = image::ImageReader::open(path)?.into_decoder() else {
                return Ok(true);
            };
            Ok(matches!(
                decoder.color_type(),
                image::ColorType::Rgb32F | image::ColorType::Rgba32F
            ) || decoder.icc_profile()?.is_some()
                || decoder.exif_metadata()?.is_some())
        }
        _ => Ok(false),
    }
}

pub(crate) fn sequence_last(source: &str, first: i32) -> Result<i32> {
    let mut last = first;
    if pattern(source, first + 1)? != pattern(source, first)? {
        while last - first < 1_000_000 && pattern(source, last + 1)?.is_file() {
            last += 1;
        }
    }
    Ok(last)
}

fn probe_file(p: &Path) -> Result<(u32, u32, Option<i32>, Option<f64>)> {
    ensure!(p.is_file(), "missing plate {}", p.display());
    if !movie(p)
        && let Ok((w, h)) = image::image_dimensions(p)
    {
        return Ok((w, h, None, None));
    }
    let v = probe_stream(p)?;
    let s = &v["streams"][0];
    let fps = s["avg_frame_rate"]
        .as_str()
        .and_then(|v| v.split_once('/'))
        .and_then(|(a, b)| Some(a.parse::<f64>().ok()? / b.parse::<f64>().ok()?))
        .filter(|n| n.is_finite() && *n > 0.);
    let count = s["nb_frames"]
        .as_str()
        .and_then(|s| s.parse().ok())
        .or_else(|| {
            let dur = s["duration"]
                .as_str()
                .or_else(|| v["format"]["duration"].as_str())?
                .parse::<f64>()
                .ok()?;
            Some((dur * fps?).round() as i32)
        });
    Ok((
        serde_json::from_value(s["width"].clone())?,
        serde_json::from_value(s["height"].clone())?,
        count,
        fps,
    ))
}
pub fn create(
    source: Option<String>,
    size: (Option<u32>, Option<u32>),
    first: i32,
    last: Option<i32>,
    fps: Option<f64>,
    brief: String,
) -> Result<Project> {
    let mut p = Project {
        version: 1,
        revision: 0,
        source: None,
        width: size.0.unwrap_or(1920),
        height: size.1.unwrap_or(1080),
        first,
        last: last.unwrap_or(first),
        fps: fps.unwrap_or(24.),
        brief,
        shapes: vec![],
        rasters: vec![],
    };
    p.validate()?;
    if let Some(src) = source {
        let path = pattern(&src, first)?;
        let (w, h, n, rate) = probe_file(&path)?;
        ensure!(
            size.0.is_none_or(|a| a == w) && size.1.is_none_or(|a| a == h),
            "plate is {w}x{h}"
        );
        p.width = w;
        p.height = h;
        if movie(&path) {
            if fps.is_none() {
                p.fps = rate.unwrap_or(24.)
            }
            if let Some(n) = n {
                let end = first.saturating_add(n.saturating_sub(1));
                ensure!(p.last <= end, "movie ends at {end}");
                p.last = last.unwrap_or(end);
            } else {
                ensure!(last.is_some(), "unknown movie length, specify last");
            }
        } else if last.is_none() {
            p.last = sequence_last(&src, first)?;
        }
        p.source = Some(
            resolve(Path::new(&src))?
                .to_str()
                .context("non-UTF8 filename")?
                .to_string(),
        );
    }
    p.validate()?;
    Ok(p)
}

/// Stream contiguous movie frames through one decoder. Seeking by frame
/// index also works with VFR and plates that carry a nonzero timecode.
struct Decoder {
    path: PathBuf,
    stamp: Option<std::time::SystemTime>,
    next: i32,
    size: (u32, u32),
    process: std::process::Child,
}
impl Drop for Decoder {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}
impl Decoder {
    fn start(
        path: &Path,
        index: i32,
        size: (u32, u32),
        stamp: Option<std::time::SystemTime>,
    ) -> Result<Self> {
        use std::process::Stdio;
        let process = ffmpeg("ffmpeg", path)
            .args(["-nostdin", "-noautorotate", "-threads", "2", "-i"])
            .arg(path)
            .args([
                "-map",
                "0:v:0",
                "-vf",
                &format!("select=gte(n\\,{index})"),
                "-fps_mode",
                "passthrough",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .context("install ffmpeg for movies")?;
        Ok(Self {
            path: path.to_owned(),
            stamp,
            next: index,
            size,
            process,
        })
    }
    fn read(&mut self) -> Result<RgbImage> {
        use std::io::Read;
        let (w, h) = self.size;
        let mut frame = RgbImage::new(w, h);
        self.process
            .stdout
            .as_mut()
            .unwrap()
            .read_exact(frame.as_mut())
            .with_context(|| format!("movie frame {} missing or incomplete", self.next))?;
        self.next += 1;
        Ok(frame)
    }
}
thread_local! {
    static DECODER:std::cell::RefCell<Option<Decoder>>=const{std::cell::RefCell::new(None)};
}
fn movie_plate(path: &Path, index: i32, p: &Project) -> Result<RgbImage> {
    let stamp = path.metadata()?.modified().ok();
    DECODER.with(|slot| {
        let size = (p.width, p.height);
        let mut decoder = match slot.take() {
            Some(d)
                if d.path == path
                    && d.stamp == stamp
                    && d.size == size
                    && (d.next..=d.next + 8).contains(&index) =>
            {
                d
            }
            _ => Decoder::start(path, index, size, stamp)?,
        };
        while decoder.next < index {
            decoder.read()?;
        }
        let result = decoder.read()?;
        if index < p.last - p.first {
            slot.replace(Some(decoder));
        }
        Ok(result)
    })
}

/// Decode small forward chunks for reverse tracks, bounded to 96 MiB of RGB.
#[derive(Default)]
pub struct ReverseFrames(Vec<(i32, RgbImage)>);
impl ReverseFrames {
    pub fn get(&mut self, p: &Project, f: i32, to: i32) -> Result<RgbImage> {
        let Some(src) = &p.source else {
            return plate(p, f);
        };
        if !movie(Path::new(src)) {
            return plate(p, f);
        }
        if self.0.last().is_none_or(|(n, _)| *n != f) {
            self.0.clear();
            let chunk = ((96 << 20) / (p.width * p.height * 3)).clamp(1, 32) as i32;
            for n in (f - chunk + 1).max(to)..=f {
                self.0.push((n, plate(p, n)?))
            }
        }
        Ok(self.0.pop().unwrap().1)
    }
}

pub fn plate(p: &Project, frame: i32) -> Result<RgbImage> {
    p.range(frame, frame)?;
    let Some(src) = &p.source else {
        return Ok(RgbImage::new(p.width, p.height));
    };
    let path = pattern(src, frame)?;
    ensure!(path.is_file(), "missing frame {}", path.display());
    if movie(&path) {
        return movie_plate(&path, frame - p.first, p);
    }
    if let Ok(im) = image::open(&path) {
        ensure!(
            (im.width(), im.height()) == (p.width, p.height),
            "plate size changed at {frame}"
        );
        return Ok(im.into_rgb8());
    }
    let mut cmd = ffmpeg("ffmpeg", &path);
    cmd.args(["-nostdin", "-noautorotate", "-threads", "2", "-i"])
        .arg(&path);
    let out = cmd
        .args([
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ])
        .output()
        .context("install ffmpeg for movies or DPX")?;
    ensure!(
        out.status.success() && out.stdout.len() == p.width as usize * p.height as usize * 3,
        "FFmpeg failed to decode frame {frame}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    RgbImage::from_raw(p.width, p.height, out.stdout).context("invalid raw frame")
}
pub fn mask(p: &Project, r: &Raster, frame: i32) -> Result<Vec<f32>> {
    let path = pattern(&r.source, frame)?;
    let img = image::open(&path).with_context(|| format!("reading mask {}", path.display()))?;
    ensure!(
        (img.width(), img.height()) == (p.width, p.height),
        "expected {}x{} at {}",
        p.width,
        p.height,
        path.display()
    );
    ensure!(
        r.component != "alpha" || img.color().has_alpha(),
        "mask has no alpha, choose luma"
    );
    // Grayscale data is coverage, never apply a display transfer function.
    let values = match r.component.as_str() {
        "luma" if img.color().channel_count() <= 2 => img.to_luma32f().into_raw(),
        c => {
            let pick = match c {
                "red" => 0,
                "green" => 1,
                "blue" => 2,
                "alpha" => 3,
                "luma" => 4,
                _ => bail!("unknown mask component"),
            };
            img.into_rgba32f()
                .pixels()
                .map(|v| {
                    if pick == 4 {
                        0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
                    } else {
                        v[pick]
                    }
                })
                .collect()
        }
    };
    Ok(values
        .into_iter()
        .map(|v| if v.is_finite() { v.clamp(0., 1.) } else { 0. })
        .collect())
}
pub fn png(bytes: &[u8], w: u32, h: u32, format: image::ExtendedColorType) -> Result<Vec<u8>> {
    let mut out = vec![];
    image::codecs::png::PngEncoder::new_with_quality(
        &mut out,
        image::codecs::png::CompressionType::Fast,
        image::codecs::png::FilterType::Adaptive,
    )
    .write_image(bytes, w, h, format)?;
    Ok(out)
}

pub fn preview(
    p: &Project,
    frame: i32,
    view: &str,
    channel: &str,
    max: u32,
    samples: u32,
    shutter: f64,
) -> Result<(Value, Vec<u8>)> {
    Review {
        view,
        channel,
        max,
        samples,
        shutter,
        crop: None,
        compare: None,
        reference: None,
    }
    .image(p, frame)
}

pub struct Review<'a> {
    pub view: &'a str,
    pub channel: &'a str,
    pub max: u32,
    pub samples: u32,
    pub shutter: f64,
    pub crop: Option<[u32; 4]>,
    pub compare: Option<&'a str>,
    pub reference: Option<&'a Project>,
}
impl Review<'_> {
    pub fn image(self, p: &Project, frame: i32) -> Result<(Value, Vec<u8>)> {
        use crate::{matte_views, render};
        let Self {
            view,
            channel,
            max,
            samples,
            shutter,
            crop,
            compare,
            reference,
        } = self;
        p.range(frame, frame)?;
        let [x, y, cw, ch] = crop.unwrap_or([0, 0, p.width, p.height]);
        ensure!(
            cw > 0
                && ch > 0
                && cw <= p.width
                && ch <= p.height
                && x <= p.width - cw
                && y <= p.height - ch,
            "crop is outside the plate"
        );
        let mut rgb = if matches!(
            view,
            "alpha" | "inverse" | "density" | "difference" | "overlap"
        ) {
            RgbImage::new(p.width, p.height)
        } else {
            plate(p, frame)?
        };
        if view != "plate" {
            // A baked review project may hold dozens of full-resolution planes.
            // Decode only the named stages for an isolated preview or comparison.
            let draw = |q: &Project, a: &str, b: &str| {
                if a == "alpha" || b == "alpha" {
                    return render::render(q, frame as f64, samples, shutter);
                }
                let mut subset = q.clone();
                subset.rasters.retain(|r| r.channel == a || r.channel == b);
                subset.shapes.retain(|s| s.channel == a || s.channel == b);
                render::render(&subset, frame as f64, samples, shutter)
            };
            let second = compare.unwrap_or(channel);
            let same = reference.is_none() && matches!(view, "difference" | "overlap");
            let r = draw(p, channel, if same { second } else { channel })?;
            let plane = r.plane(channel)?;
            match view {
                "difference" | "overlap" => {
                    let other = reference.map(|q| draw(q, second, second)).transpose()?;
                    let b = other
                        .as_ref()
                        .unwrap_or(&r)
                        .plane(compare.unwrap_or(channel))?;
                    if view == "difference" {
                        matte_views::difference(&mut rgb, plane, b)?;
                    } else {
                        matte_views::overlap(&mut rgb, plane, b)?;
                    }
                }
                "alpha" | "overlay" | "black" | "white" => {
                    for (pix, &a) in rgb.pixels_mut().zip(plane) {
                        if view == "alpha" {
                            pix.0 = [(a * 255.).round() as u8; 3];
                        } else if view == "overlay" {
                            for (v, t) in pix.0.iter_mut().zip([10., 234., 210.]) {
                                *v = (*v as f32 * (1. - a * 0.49) + t * a * 0.49) as u8;
                            }
                        } else {
                            let bg = if view == "white" { 255. } else { 0. };
                            for v in &mut pix.0 {
                                *v = (*v as f32 * a + bg * (1. - a)) as u8;
                            }
                        }
                    }
                }
                _ => matte_views::apply(&mut rgb, plane, view, (x + cw / 2) as usize)?,
            }
        }
        if crop.is_some() {
            rgb = image::imageops::crop_imm(&rgb, x, y, cw, ch).to_image();
        }
        if max != 0 && cw.max(ch) > max {
            rgb = image::imageops::thumbnail(
                &rgb,
                max.min((max as f64 * cw as f64 / ch as f64).round() as u32)
                    .max(1),
                max.min((max as f64 * ch as f64 / cw as f64).round() as u32)
                    .max(1),
            );
        }
        let (w, h) = rgb.dimensions();
        Ok((
            json!({"revision":p.revision,"frame":frame,"view":view,"size":[w,h],"plate_size":[p.width,p.height],"to_plate_origin":[x,y],"to_plate_scale":[cw as f64/w as f64,ch as f64/h as f64],"channel":channel,"compare":compare,"reference_revision":reference.map(|q|q.revision)}),
            png(&rgb, w, h, image::ExtendedColorType::Rgb8)?,
        ))
    }
}

#[cfg(test)]
mod color_tests {
    use super::*;

    #[test]
    fn keep_unknown_and_bt709_movies_direct() {
        assert!(!managed_stream(&json!({})));
        assert!(!managed_stream(
            &json!({"color_primaries":"bt709","color_transfer":"bt709","color_space":"bt709"})
        ));
        for tags in [
            json!({"color_transfer":"smpte2084"}),
            json!({"color_transfer":"arib-std-b67"}),
            json!({"color_transfer":"iec61966-2-1"}),
            json!({"color_primaries":"smpte432"}),
            json!({"color_space":"bt2020nc"}),
        ] {
            assert!(managed_stream(&tags), "{tags}");
        }
    }

    #[test]
    fn explicit_png_tag_routes_to_the_model_worker() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("plate.png");
        RgbImage::new(4, 4).save(&path)?;
        assert!(!needs_proxy(&path)?);
        // A valid sRGB chunk (perceptual intent) immediately after IHDR.
        let mut bytes = std::fs::read(&path)?;
        bytes.splice(33..33, *b"\x00\x00\x00\x01sRGB\x00\xae\xce\x1c\xe9");
        std::fs::write(&path, bytes)?;
        assert!(needs_proxy(&path)?);
        assert_eq!(image::image_dimensions(&path)?, (4, 4));
        Ok(())
    }
}
