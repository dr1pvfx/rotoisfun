//! One registry per stdio server. No request bodies, raw error chains or
//! provider options are kept in the registry. Never hold its lock during a
//! solve, while calling a helper or when decoding a finished report.
use anyhow::{Context, Result};
use rmcp::model::CallToolResult;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use uuid::Uuid;

const ACTIVE: usize = 4;
const HISTORY: usize = 16;
const MAX_BYTES: usize = 2 * 1024 * 1024;

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct Status {
    /// Opaque ID returned by submit_solve, submit_matchmove, submit_hdri, submit_grade_prep, submit_denoise or submit_regrain in this server session.
    pub job: String,
}

type Stage = Arc<Mutex<String>>;

#[derive(Clone, Default)]
pub(super) struct Jobs(Arc<Mutex<Registry>>);

#[derive(Default)]
struct Registry {
    running: HashMap<String, (Instant, Stage)>,
    finished: VecDeque<(String, Arc<[u8]>)>,
}

fn running(id: &str, stage: &str, elapsed: Duration) -> Value {
    json!({"job":id,"state":"running","stage":stage,"elapsed_seconds":elapsed.as_secs_f64()})
}

// Preserve actionable errors while excluding arbitrary file paths, values
// supplied in model options and third-party diagnostics from retained jobs.
fn diagnosis(error: &anyhow::Error) -> &'static str {
    let message = format!("{error:#}");
    for (needle, reason) in [
        (
            "revision conflict",
            "Revision conflict. Inspect the project and rebase before resubmitting.",
        ),
        (
            "outside MCP root",
            "A path is outside the configured MCP root.",
        ),
        (
            "--enable-resolve",
            "Start the server with --enable-resolve for live Resolve access.",
        ),
        (
            "plate output directory",
            "Choose a fresh plate output directory.",
        ),
        (
            "plate prep:",
            "Plate prep failed. Run denoise or regrain with dry_run=true and check the media, settings and local diagnostics.",
        ),
        (
            "HDRI output directory",
            "Choose a fresh HDRI output directory.",
        ),
        (
            "No reliable pure rotation",
            "Check overlap, focal length and motion. Split at cuts, use a camera solve or choose fixed alignment for a locked plate.",
        ),
        (
            "Timed out waiting for matchmove",
            "The matchmove solve did not publish in time. Check its job status and output directory.",
        ),
        (
            "HDRI prep:",
            "HDRI generation failed. Run hdri with dry_run=true and check the plate, exposure, holdout and camera settings.",
        ),
        (
            "grading output directory",
            "Choose a fresh grading output directory.",
        ),
        (
            "grading prep:",
            "Grading failed. Check this shot with grade_prep dry_run=true, inspect its media, models and color settings, then check local diagnostics.",
        ),
        (
            "matchmove prep:",
            "Matchmove failed. Check stage, camera motion, lens, holdouts and local diagnostics.",
        ),
        ("refinement directory", "Choose a fresh output directory."),
        (
            "unregistered helper",
            "Helper unavailable. Check models and restart with the required registration.",
        ),
        ("missing in plan", "Target missing from the saved plan."),
        (
            "method changes",
            "Split the solve at changes of material or backing.",
        ),
        (
            "plan",
            "Check the saved plan against this assessment, plate and range.",
        ),
        (
            "range",
            "Check the requested frame range against the project and plan.",
        ),
        (
            "prompt",
            "Check prompts and visible intervals for this target.",
        ),
        ("cut", "Review and classify cuts in the saved plan."),
        (
            "channel",
            "Check the requested input and control channels with inspect.",
        ),
        (
            "failed (",
            "A model helper failed. Check its local diagnostics before resubmitting.",
        ),
    ] {
        if message.contains(needle) {
            return reason;
        }
    }
    if error.is::<std::io::Error>() {
        "File operation failed. Check the linked media, plan and output permissions."
    } else {
        "Solve failed. Check the reported stage and run solve with dry_run=true for validation."
    }
}

impl Jobs {
    pub fn submit(
        &self,
        solve: impl FnOnce(Stage) -> Result<Value> + Send + 'static,
    ) -> CallToolResult {
        let job = Uuid::new_v4().to_string();
        let start = Instant::now();
        let stage = Arc::new(Mutex::new("starting".to_owned()));
        {
            let mut registry = self.0.lock().unwrap();
            if registry.running.len() >= ACTIVE {
                return CallToolResult::structured_error(
                    json!({"error":"Four solves already active. Poll solve_status and submit again when a slot is free."}),
                );
            }
            registry.running.insert(job.clone(), (start, stage.clone()));
        }
        let reply = CallToolResult::structured(running(&job, "starting", Duration::ZERO));
        let jobs = self.clone();
        tokio::task::spawn_blocking(move || {
            let result = match catch_unwind(AssertUnwindSafe(|| solve(stage.clone()))) {
                Ok(Ok(value)) => Ok(value),
                Ok(Err(err)) => Err(diagnosis(&err)),
                Err(_) => Err("The solve worker panicked. Check server diagnostics."),
            };
            let last = stage.lock().unwrap_or_else(|e| e.into_inner()).clone();
            jobs.finish(job, start.elapsed(), &last, result);
        });
        reply
    }

    fn finish(&self, job: String, elapsed: Duration, stage: &str, result: Result<Value, &str>) {
        let mut reply = running(&job, stage, elapsed);
        match result {
            Ok(value) => {
                reply["state"] = json!("completed");
                reply["stage"] = json!("complete");
                reply["result"] = value;
            }
            Err(error) => {
                reply["state"] = json!("failed");
                reply["error"] = json!(error);
            }
        }
        let mut data = serde_json::to_vec(&reply).unwrap();
        if data.len() > MAX_BYTES {
            let dry = reply["result"]["dry_run"] == true;
            reply.as_object_mut().unwrap().remove("result");
            reply["result_omitted"] = json!(true);
            reply["message"] = json!(if dry {
                "Large dry-run report. Request it with synchronous solve and dry_run=true."
            } else {
                "Large solve report. Read report.json in the requested output directory."
            });
            data = serde_json::to_vec(&reply).unwrap();
        }
        let bytes = data.into();
        let mut registry = self.0.lock().unwrap();
        registry.running.remove(&job);
        registry.finished.push_back((job, bytes));
        if registry.finished.len() > HISTORY {
            registry.finished.pop_front();
        }
    }

    pub fn status(&self, job: &str) -> Result<Value> {
        let data = {
            let registry = self.0.lock().unwrap();
            if let Some((start, stage)) = registry.running.get(job) {
                let progress = stage.lock().unwrap_or_else(|e| e.into_inner());
                return Ok(running(job, &progress, start.elapsed()));
            }
            registry
                .finished
                .iter()
                .find(|(id, _)| id == job)
                .context(
                    "Unknown or expired job. Poll the same live server that accepted submit_solve.",
                )?
                .1
                .clone()
        };
        Ok(serde_json::from_slice(&data)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, thread};

    fn wait(jobs: &Jobs, id: &str) -> Value {
        let start = Instant::now();
        loop {
            let r = jobs.status(id).unwrap();
            if r["state"] != "running" {
                return r;
            }
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "job still running"
            );
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn bounded_background_jobs_share_only_the_server_that_submitted_them() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let _entered = runtime.enter();
        let jobs = Jobs::default();
        let mut running = vec![];
        for i in 0..ACTIVE {
            let (send, recv) = mpsc::channel();
            let (ready, started) = mpsc::channel();
            let result = jobs
                .submit(move |stage| {
                    *stage.lock().unwrap() = "tracking".to_owned();
                    ready.send(())?;
                    recv.recv_timeout(Duration::from_secs(5))?;
                    Ok(json!({"index":i}))
                })
                .structured_content
                .unwrap();
            assert_eq!(result["state"], "running");
            started.recv_timeout(Duration::from_secs(5)).unwrap();
            let id = result["job"].as_str().unwrap();
            assert_eq!(jobs.clone().status(id).unwrap()["stage"], "tracking");
            assert!(Jobs::default().status(id).is_err());
            running.push((id.to_string(), send));
        }
        assert_eq!(jobs.submit(|_| Ok(Value::Null)).is_error, Some(true));
        for (i, (id, release)) in running.into_iter().enumerate() {
            release.send(()).unwrap();
            let done = wait(&jobs, &id);
            assert_eq!(done["state"], "completed");
            assert_eq!(done["result"]["index"], i);
            assert_eq!(jobs.status(&id).unwrap(), done);
        }
        // A failed solve still frees its slot and remains pollable.
        let fail = jobs
            .submit(|_| anyhow::bail!("revision conflict at /private/project"))
            .structured_content
            .unwrap();
        let r = wait(&jobs, fail["job"].as_str().unwrap());
        assert_eq!(r["state"], "failed");
        assert!(r["error"].as_str().unwrap().contains("Revision conflict"));
        assert!(!r.to_string().contains("/private"));
    }

    #[test]
    fn completed_results_expire_and_large_reports_stay_on_disk() {
        let jobs = Jobs::default();
        for index in 0..=HISTORY {
            jobs.finish(
                index.to_string(),
                Duration::ZERO,
                "done",
                Ok(json!({"test":index})),
            );
        }
        assert!(jobs.status("0").is_err());
        assert_eq!(jobs.status("1").unwrap()["result"]["test"], 1);
        jobs.finish(
            "big".to_owned(),
            Duration::ZERO,
            "done",
            Ok(json!({"payload":"a".repeat(MAX_BYTES)})),
        );
        let r = jobs.status("big").unwrap();
        assert_eq!(r["result_omitted"], true);
        assert!(r.get("result").is_none());
        assert!(jobs.status("1").is_err());
    }
}
