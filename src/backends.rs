//! Inference profiles are loaded by the operator at startup. Neither the shot
//! nor an MCP call controls the destination, credentials or workflow graph.
mod comfy;
mod transport;

use crate::{
    media,
    model::{Project, Raster},
};
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use image::ImageDecoder;
use reqwest::{Url, blocking::multipart, header::HeaderName};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{BufRead, BufReader, Cursor},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use transport::FrameRequest;

type Fields = Map<String, Value>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    profiles: BTreeMap<String, Profile>,
}

#[derive(Deserialize)]
pub struct Profile {
    url: String,
    #[serde(default)]
    allow_remote: bool,
    token_env: Option<String>,
    token_header: Option<String>,
    timeout_seconds: Option<u64>,
    component: Option<String>,
    #[serde(flatten)]
    service: Service,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
enum Service {
    Comfyui {
        workflow: PathBuf,
        input_node: String,
        trimap_node: Option<String>,
        output_node: String,
        #[serde(default)]
        bindings: BTreeMap<String, [String; 2]>,
        #[serde(skip)]
        graph: Value,
    },
    Http {
        #[serde(default)]
        fields: Fields,
        #[serde(default)]
        options: BTreeSet<String>,
        image_field: Option<String>,
        trimap_field: Option<String>,
        mask_field: Option<String>,
        #[serde(default)]
        multipart: bool,
    },
}

fn scalar(v: &Value) -> bool {
    v.is_boolean() || v.is_number() || v.is_string()
}

fn label(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
}

pub fn load(path: &Path) -> Result<BTreeMap<String, Profile>> {
    let File { mut profiles } =
        serde_json::from_slice(&fs::read(path).context("reading --backends file")?)
            .context("invalid --backends JSON")?;
    for (name, profile) in &mut profiles {
        ensure!(
            label(name),
            "backend profile names need 1–128 ASCII letters, digits, dots, underscores or hyphens"
        );
        profile
            .prepare(path.parent().unwrap_or(Path::new(".")))
            .with_context(|| format!("invalid backend profile {name}"))?;
    }
    Ok(profiles)
}

fn loopback(url: &Url) -> bool {
    matches!(url.host_str(), Some("localhost" | "[::1]"))
        || url
            .host_str()
            .and_then(|h| h.parse::<std::net::Ipv4Addr>().ok())
            .is_some_and(|ip| ip.is_loopback())
}

impl Profile {
    pub fn component(&self) -> &str {
        self.component.as_deref().unwrap_or("luma")
    }

    fn trimap_target(&self) -> Option<&str> {
        match &self.service {
            Service::Comfyui { trimap_node, .. } => trimap_node.as_deref(),
            Service::Http { trimap_field, .. } => trimap_field.as_deref(),
        }
    }

    fn endpoint(&self) -> Result<Url> {
        let url = Url::parse(&self.url).context("invalid backend URL")?;
        ensure!(
            matches!(url.scheme(), "http" | "https")
                && url.has_host()
                && url.username().is_empty()
                && url.password().is_none()
                && url.query().is_none()
                && url.fragment().is_none(),
            "use an HTTP(S) URL without credentials, query or fragment"
        );
        ensure!(
            loopback(&url) || self.allow_remote,
            "remote uploads require allow_remote: true"
        );
        ensure!(
            loopback(&url) || url.scheme() == "https",
            "remote inference requires HTTPS"
        );
        Ok(url)
    }

    fn prepare(&mut self, dir: &Path) -> Result<()> {
        self.endpoint()?;
        ensure!(
            matches!(
                self.component(),
                "luma" | "alpha" | "red" | "green" | "blue"
            ),
            "unknown mask component"
        );
        ensure!(
            (1..=3600).contains(&self.timeout_seconds.unwrap_or(120)),
            "timeout_seconds must be 1–3600"
        );
        if let Some(var) = &self.token_env {
            ensure!(label(var), "invalid token_env name");
        }
        if let Some(header) = &self.token_header {
            ensure!(self.token_env.is_some(), "token_header needs token_env");
            let name = HeaderName::from_bytes(header.as_bytes())?;
            ensure!(
                !matches!(
                    name.as_str(),
                    "host"
                        | "content-length"
                        | "content-type"
                        | "transfer-encoding"
                        | "connection"
                        | "proxy-authorization"
                        | "upgrade"
                ),
                "invalid token header"
            );
        }
        match &mut self.service {
            Service::Comfyui {
                workflow,
                input_node,
                trimap_node,
                output_node,
                bindings,
                graph,
            } => {
                *graph = comfy::load(
                    &dir.join(&*workflow),
                    input_node,
                    trimap_node.as_deref(),
                    output_node,
                    bindings,
                )?;
            }
            Service::Http {
                fields,
                options,
                image_field,
                trimap_field,
                mask_field,
                multipart,
            } => {
                let image = image_field.as_deref().unwrap_or("image");
                ensure!(
                    label(image) && label(mask_field.as_deref().unwrap_or("mask")),
                    "invalid image_field or mask_field"
                );
                ensure!(
                    !fields.contains_key(image)
                        && !options.contains(image)
                        && !options.contains("trimap")
                        && options.iter().all(|k| label(k) && !fields.contains_key(k)),
                    "HTTP options, fields and image_field must be distinct. The trimap option is reserved"
                );
                if let Some(key) = trimap_field {
                    ensure!(
                        label(key)
                            && key != image
                            && !fields.contains_key(key)
                            && !options.contains(key),
                        "trimap_field must be a distinct HTTP request field"
                    );
                }
                ensure!(
                    !*multipart || fields.iter().all(|(k, v)| label(k) && scalar(v)),
                    "multipart fields require simple names and scalar values"
                );
            }
        }
        Ok(())
    }

    pub fn describe(&self) -> Value {
        let (kind, mut keys): (&str, Vec<&str>) = match &self.service {
            Service::Comfyui { bindings, .. } => {
                ("comfyui", bindings.keys().map(String::as_str).collect())
            }
            Service::Http { options, .. } => ("http", options.iter().map(String::as_str).collect()),
        };
        let guided = self.trimap_target().is_some();
        if guided {
            keys.push("trimap");
        }
        let mut description = json!({"kind":kind,"options":keys,"component":self.component(),
            "remote":!loopback(&self.endpoint().expect("validated profile"))});
        if guided {
            description["trimap"] = Value::Bool(true);
        }
        description
    }

    // Validate before the first upload. Don't let an agent replace the image
    // input, node wiring, model constants or fields outside the allowlist.
    fn payload(&self, options: &Fields) -> Result<Value> {
        ensure!(
            options.values().all(scalar),
            "backend options must be strings, numbers or booleans"
        );
        match &self.service {
            Service::Comfyui {
                graph, bindings, ..
            } => {
                let mut graph = graph.clone();
                for (key, value) in options {
                    let [node, input] = bindings.get(key).context("unknown ComfyUI option")?;
                    let target = &mut graph[node]["inputs"][input];
                    ensure!(
                        std::mem::discriminant(target) == std::mem::discriminant(value),
                        "ComfyUI option {key} has the wrong type"
                    );
                    *target = value.clone();
                }
                Ok(graph)
            }
            Service::Http {
                fields,
                options: allowed,
                ..
            } => {
                ensure!(
                    options.keys().all(|k| allowed.contains(k)),
                    "unknown HTTP option"
                );
                let mut payload = fields.clone();
                payload.extend(options.clone());
                Ok(Value::Object(payload))
            }
        }
    }

    pub fn run(&self, p: &Project, raster: &Raster, options: &Value) -> Result<()> {
        let mut options = options
            .as_object()
            .context("expected options object")?
            .clone();
        let guide = if let Some(target) = self.trimap_target() {
            let id = options
                .remove("trimap")
                .context("backend requires a trimap raster ID")?;
            let id = id.as_str().context("trimap must be a raster ID")?;
            let r = p
                .rasters
                .iter()
                .find(|r| r.id == id && r.id != raster.id)
                .context("trimap raster not found")?;
            ensure!(
                r.component == "luma" && r.first <= p.first && r.last >= p.last,
                "trimap requires a luma raster covering the requested range"
            );
            Some((target, r))
        } else {
            None
        };
        let mut payload = self.payload(&options)?;
        let url = self.endpoint()?;
        let client = transport::client(self.token_env.as_deref(), self.token_header.as_deref())?;
        let timeout = Duration::from_secs(self.timeout_seconds.unwrap_or(120));
        let limit = (p.width as usize * p.height as usize * 8 + (1 << 20)).min(128 << 20);
        // Check the whole guide before submitting any work. Revalidate each
        // frame when reading it for transmission, keeping memory bounded.
        if let Some((_, r)) = guide {
            for f in p.first..=p.last {
                trimap(p, r, f).with_context(|| format!("checking trimap frame {f}"))?;
            }
        }
        for f in p.first..=p.last {
            let guide = guide
                .map(|(target, r)| -> Result<_> {
                    let pixels = trimap(p, r, f)?;
                    let png = media::png(&pixels, p.width, p.height, image::ExtendedColorType::L8)?;
                    Ok((target, png))
                })
                .transpose()?;
            let frame = media::plate(p, f)?;
            let png = media::png(
                frame.as_raw(),
                p.width,
                p.height,
                image::ExtendedColorType::Rgb8,
            )?;
            let request = FrameRequest {
                client: &client,
                url: &url,
                deadline: Instant::now() + timeout,
            };
            let mask = match &self.service {
                Service::Comfyui {
                    input_node,
                    output_node,
                    ..
                } => request.comfy(&mut payload, (input_node, png), guide, output_node, limit),
                Service::Http {
                    image_field,
                    mask_field,
                    multipart,
                    ..
                } => request.http(
                    &payload,
                    (image_field.as_deref().unwrap_or("image"), png),
                    guide,
                    mask_field.as_deref().unwrap_or("mask"),
                    *multipart,
                    limit,
                ),
            }
            .with_context(|| format!("inference on frame {f}"))?;
            // Verify dimensions from the header before allocating decoded pixels.
            let size = image::ImageReader::with_format(Cursor::new(&mask), image::ImageFormat::Png)
                .into_dimensions()
                .context("expected a PNG matte")?;
            ensure!(
                size == (p.width, p.height),
                "backend returned the wrong dimensions at frame {f}, expected {}x{}",
                p.width,
                p.height
            );
            fs::write(media::pattern(&raster.source, f)?, mask)?;
            // Reject invalid frames before submitting more (possibly paid) jobs.
            media::mask(p, raster, f)?;
        }
        Ok(())
    }
}

// A trimap is data, never a plate or an arbitrary RGB image. Resolve every
// sequence member inside the MCP root. Only the checked samples leave disk.
fn trimap(p: &Project, r: &Raster, f: i32) -> Result<Vec<u8>> {
    let path = media::pattern(&r.source, f)?;
    let mut file = BufReader::new(fs::File::open(path)?);
    // The PNG decoder expands lower bit depths to L8. Check the original
    // IHDR bit depth and color type as well as validating the decoded image.
    ensure!(
        file.fill_buf()?.get(24..26) == Some(&[8, 0]),
        "trimap must be a grayscale PNG8"
    );
    let decoder = image::codecs::png::PngDecoder::new(file)?;
    ensure!(
        decoder.dimensions() == (p.width, p.height) && decoder.color_type() == image::ColorType::L8,
        "expected a full-resolution grayscale PNG8 trimap"
    );
    let mut pixels = vec![0; p.width as usize * p.height as usize];
    decoder.read_image(&mut pixels)?;
    ensure!(
        pixels.iter().all(|v| matches!(v, 0 | 128 | 255)),
        "trimap values must be 0, 128 or 255"
    );
    Ok(pixels)
}

impl FrameRequest<'_> {
    fn http(
        &self,
        payload: &Value,
        (image_field, png): (&str, Vec<u8>),
        guide: Option<(&str, Vec<u8>)>,
        mask_field: &str,
        multipart: bool,
        limit: usize,
    ) -> Result<Vec<u8>> {
        let request = self.client.post(self.url.clone());
        let request = if multipart {
            let mut form =
                multipart::Form::new().part(image_field.to_owned(), transport::image(png)?);
            if let Some((key, trimap)) = guide {
                form = form.part(key.to_owned(), transport::image(trimap)?);
            }
            for (key, value) in payload.as_object().unwrap() {
                let text = value
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| value.to_string());
                form = form.text(key.clone(), text);
            }
            request.multipart(form)
        } else {
            let mut data = payload.clone();
            data[image_field] = Value::String(STANDARD.encode(png));
            if let Some((key, trimap)) = guide {
                data[key] = Value::String(STANDARD.encode(trimap));
            }
            request.json(&data)
        };
        let bytes = self.send(request, limit * 4 / 3 + 65536)?;
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            ensure!(bytes.len() <= limit, "oversized PNG response");
            return Ok(bytes);
        }
        let reply: Value = serde_json::from_slice(&bytes).context("expected PNG or JSON matte")?;
        let encoded = reply[mask_field]
            .as_str()
            .context("missing base64 matte field")?;
        let mask = STANDARD
            .decode(
                encoded
                    .strip_prefix("data:image/png;base64,")
                    .unwrap_or(encoded),
            )
            .context("invalid base64 PNG matte")?;
        ensure!(mask.len() <= limit, "oversized PNG response");
        Ok(mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(value: Value) -> Result<Profile> {
        let mut p: Profile = serde_json::from_value(value)?;
        p.prepare(Path::new("."))?;
        Ok(p)
    }

    #[test]
    fn only_loopback_is_local_and_discovery_omits_private_configuration() {
        for url in [
            "http://[::1]:8188",
            "http://localhost:9000",
            "http://127.0.0.1",
        ] {
            let p = profile(json!({"kind":"http","url":url})).unwrap();
            assert_eq!(p.describe()["remote"], false);
        }
        for url in [
            "https://localhost.invalid",
            "http://127.0.0.1.example.org/",
            "https://[::ffff:192.0.2.1]",
            "http://localhost?auth=hidden",
            "http://secret@localhost/",
            "file:///tmp/frame.png",
        ] {
            assert!(profile(json!({"kind":"http","url":url})).is_err());
        }
        let p = profile(json!({"kind":"http","url":"https://photo.example/model",
            "allow_remote":true,"token_env":"PRIVATE_API_KEY","fields":{"name":"private"},
            "options":["text"]}))
        .unwrap();
        assert_eq!(
            p.describe(),
            json!({
                "kind":"http","remote":true,"options":["text"],"component":"luma"
            })
        );
    }

    #[test]
    fn cannot_override_static_fields_or_bind_nonscalar_payloads() {
        let mut v = json!({"kind":"http","url":"http://localhost","fields":{"model":"demo"}});
        for key in ["image", "model"] {
            v["options"] = json!([key]);
            assert!(profile(v.clone()).is_err());
        }
        v["options"] = json!(["text"]);
        let p = profile(v).unwrap();
        let data = json!({"text":"the white coat"});
        let payload = p.payload(data.as_object().unwrap()).unwrap();
        assert_eq!(payload, json!({"model":"demo","text":"the white coat"}));
        for invalid in [
            json!({"text":[1,2]}),
            json!({"url":"other"}),
            json!({"text":null}),
        ] {
            assert!(p.payload(invalid.as_object().unwrap()).is_err());
        }
    }

    #[test]
    fn workflow_is_snapshotted_and_values_do_not_leak_between_calls() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("profiles.json");
        let graph = dir.path().join("mask.json");
        let save = |target: &Path, v: Value| fs::write(target, v.to_string()).unwrap();
        save(
            &graph,
            json!({
                "1":{"class_type":"LoadImage","inputs":{"image":"placeholder.png"}},
                "2":{"class_type":"Matte","inputs":{"image":["1",0],"text":"hair"}},
                "3":{"class_type":"SaveImage","inputs":{"images":["2",0]}}
            }),
        );
        let mut config = json!({"profiles":{"demo":{
            "kind":"comfyui","url":"http://localhost","workflow":"mask.json",
            "input_node":"1","output_node":"3","bindings":{"text":["2","text"]}
        }}});
        save(&path, config.clone());
        let registry = load(&path).unwrap();
        for bad in [
            json!(["1", "image"]),
            json!(["2", "image"]),
            json!(["2", "missing"]),
        ] {
            config["profiles"]["demo"]["bindings"]["text"] = bad;
            save(&path, config.clone());
            assert!(load(&path).is_err());
        }
        fs::remove_file(graph).unwrap();
        let p = &registry["demo"];
        let graph = p
            .payload(json!({"text":"shirt"}).as_object().unwrap())
            .unwrap();
        assert_eq!(graph["2"]["inputs"]["text"], "shirt");
        assert_eq!(graph["2"]["inputs"]["image"], json!(["1", 0]));
        assert_eq!(
            p.payload(&Fields::new()).unwrap()["2"]["inputs"]["text"],
            "hair"
        );
    }
}
