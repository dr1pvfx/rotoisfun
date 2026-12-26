//! Local/server ComfyUI API. Routes follow
//! https://docs.comfy.org/development/comfyui-server/comms_routes
use super::{
    label, scalar,
    transport::{self, FrameRequest},
};
use anyhow::{Context, Result, ensure};
use reqwest::{
    Url,
    blocking::{RequestBuilder, multipart},
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
    thread,
    time::Duration,
};

pub(super) fn load(
    path: &Path,
    input: &str,
    output: &str,
    bindings: &BTreeMap<String, [String; 2]>,
) -> Result<Value> {
    let graph: Value = serde_json::from_slice(
        &fs::read(path).with_context(|| format!("reading ComfyUI workflow {}", path.display()))?,
    )
    .context("invalid ComfyUI workflow JSON")?;
    ensure!(
        graph.as_object().is_some_and(|nodes| nodes
            .values()
            .all(|n| n["class_type"].is_string() && n["inputs"].is_object())),
        "expected the ComfyUI API format keyed by node ID"
    );
    ensure!(
        graph[input]["inputs"]["image"].is_string(),
        "expected input_node with a string image input"
    );
    ensure!(
        graph.get(output).is_some(),
        "output_node missing from workflow"
    );
    let mut seen = BTreeSet::new();
    for (name, pair @ [node, key]) in bindings {
        ensure!(
            label(name)
                && seen.insert(pair)
                && scalar(&graph[node]["inputs"][key])
                && !(node == input && key == "image"),
            "ComfyUI bindings require distinct existing scalar inputs other than input_node.image"
        );
    }
    Ok(graph)
}

// Treat values returned by the server as data. Never follow a result URL.
fn image_name(data: &Value, key: &str) -> Result<(String, String)> {
    let name = data[key].as_str().context("missing ComfyUI image name")?;
    let folder = data["subfolder"].as_str().unwrap_or("").replace('\\', "/");
    let safe = |s: &str| {
        !matches!(s, "" | "." | "..")
            && !s.contains(['/', '\\', ':'])
            && !s.chars().any(char::is_control)
    };
    ensure!(
        safe(name) && (folder.is_empty() || folder.split('/').all(safe)),
        "invalid ComfyUI image name or subfolder"
    );
    Ok((folder, name.to_owned()))
}

impl FrameRequest<'_> {
    fn route(&self, segments: &[&str]) -> Url {
        let mut url = self.url.clone();
        url.path_segments_mut()
            .expect("HTTP base URL")
            .pop_if_empty()
            .extend(segments);
        url
    }

    fn metadata(&self, request: RequestBuilder) -> Result<Value> {
        let bytes = self.send(request, 16 << 20)?;
        serde_json::from_slice(&bytes).context("invalid ComfyUI JSON response")
    }

    pub(super) fn comfy(
        &self,
        graph: &mut Value,
        input: &str,
        output: &str,
        png: Vec<u8>,
        limit: usize,
    ) -> Result<Vec<u8>> {
        let form = multipart::Form::new()
            .part("image", transport::image(png)?)
            .text("type", "input");
        let upload = self
            .metadata(
                self.client
                    .post(self.route(&["upload", "image"]))
                    .multipart(form),
            )
            .context("ComfyUI upload")?;
        let (folder, name) = image_name(&upload, "name")?;
        graph[input]["inputs"]["image"] = Value::String(if folder.is_empty() {
            name
        } else {
            format!("{folder}/{name}")
        });
        let job = json!({"prompt":graph, "client_id":uuid::Uuid::new_v4().to_string()});
        let queued = self
            .metadata(self.client.post(self.route(&["prompt"])).json(&job))
            .context("submitting ComfyUI workflow")?;
        let id = queued["prompt_id"]
            .as_str()
            .context("ComfyUI rejected prompt")?;
        ensure!(
            label(id) && !matches!(id, "." | ".."),
            "invalid ComfyUI prompt ID"
        );
        let history = self.route(&["history", id]);
        let result = loop {
            let jobs = self
                .metadata(self.client.get(history.clone()))
                .context("ComfyUI history")?;
            ensure!(jobs.is_object(), "invalid ComfyUI history");
            if let Some(job) = jobs.get(id) {
                let status = &job["status"];
                ensure!(
                    status["status_str"] != "error" && status["completed"] != false,
                    "ComfyUI workflow failed"
                );
                let images = job["outputs"][output]["images"]
                    .as_array()
                    .context("no image at ComfyUI output_node")?;
                ensure!(
                    images.len() == 1,
                    "expected exactly one image at ComfyUI output_node"
                );
                break images[0].clone();
            }
            thread::sleep(Duration::from_millis(200).min(self.remaining()?));
        };
        let (folder, name) = image_name(&result, "filename")?;
        let kind = result["type"].as_str().unwrap_or("output");
        ensure!(
            matches!(kind, "output" | "temp"),
            "unexpected ComfyUI image type"
        );
        let request = self.client.get(self.route(&["view"])).query(&[
            ("filename", name.as_str()),
            ("subfolder", folder.as_str()),
            ("type", kind),
        ]);
        self.send(request, limit)
            .context("downloading ComfyUI matte")
    }
}
