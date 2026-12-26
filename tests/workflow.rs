use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Command, Stdio},
};
use tempfile::tempdir;
const BIN: &str = env!("CARGO_BIN_EXE_rotoisfun");

fn cli(root: &Path, args: &[&str]) -> Value {
    let run = Command::new(BIN)
        .current_dir(root)
        .args(args)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{args:?} {}",
        String::from_utf8_lossy(&run.stderr)
    );
    serde_json::from_slice(&run.stdout).unwrap()
}

#[test]
fn keyed_curves_roundtrip_and_atomic_conflict() {
    let temp = tempdir().unwrap();
    let dir = temp.path();
    cli(
        dir,
        &[
            "init",
            "shot.roto",
            "--first",
            "1001",
            "--last",
            "1020",
            "--width",
            "640",
            "--height",
            "360",
        ],
    );
    let example = include_str!("../skills/rotoisfun/references/tools.md")
        .split("```json")
        .nth(1)
        .unwrap()
        .split("```")
        .next()
        .unwrap();
    let req: Value = serde_json::from_str(example).unwrap();
    cli(
        dir,
        &[
            "apply",
            "shot.roto",
            "--revision",
            "0",
            "--json",
            &req["edits"].to_string(),
        ],
    );
    let key = cli(
        dir,
        &[
            "inspect",
            "shot.roto",
            "--frame",
            "1006",
            "--id",
            "front tire",
        ],
    );
    assert_eq!(key["key"]["points"][0]["p"], json!([180.0, 98.5]));
    let apply = |s: &str| {
        Command::new(BIN)
            .current_dir(dir)
            .args(["apply", "shot.roto", "--revision", "1", "--json", s])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    };
    let old = fs::read(dir.join("shot.roto")).unwrap();
    let failed = apply(r#"[{"op":"delete","id":"fence"},{"op":"delete","id":"missing"}]"#)
        .wait_with_output()
        .unwrap();
    assert!(!failed.status.success());
    assert_eq!(old, fs::read(dir.join("shot.roto")).unwrap());
    let writers: Vec<_> = (0..8)
        .map(|_| apply(r#"[{"op":"split","id":"front tire","index":3}]"#))
        .collect();
    let results: Vec<_> = writers
        .into_iter()
        .map(|w| w.wait_with_output().unwrap())
        .collect();
    assert_eq!(results.iter().filter(|r| r.status.success()).count(), 1);
    for failure in results.iter().filter(|r| !r.status.success()) {
        assert!(String::from_utf8_lossy(&failure.stderr).contains("revision conflict"));
    }
    let stored = cli(dir, &["inspect", "shot.roto", "--id", "front tire"]);
    assert_eq!(stored["revision"], 2);
    for key in stored["shape"]["keys"].as_object().unwrap().values() {
        assert_eq!(key["points"].as_array().unwrap().len(), 5);
    }
}

#[test]
fn sequence_to_soft_and_traced_mattes() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    for f in 1001..=1003 {
        let im = image::RgbImage::from_fn(80, 48, |x, y| {
            if (x as i32 - f + 1001 - 25).abs() < 12 && (10..40).contains(&y) {
                image::Rgb([240, 5, 50])
            } else {
                image::Rgb([10, 255, 0])
            }
        });
        im.save(root.join(format!("plate.{f}.png"))).unwrap();
    }
    let init = cli(
        root,
        &[
            "init",
            "seq.roto",
            "--source",
            "plate.%04d.png",
            "--first",
            "1001",
        ],
    );
    assert_eq!(init["last"], 1003);
    cli(
        root,
        &[
            "assist",
            "seq.roto",
            "--helper",
            "chroma",
            "--revision",
            "0",
            "--id",
            "raw",
        ],
    );
    cli(
        root,
        &[
            "assist",
            "seq.roto",
            "--helper",
            "guided",
            "--revision",
            "1",
            "--id",
            "soft",
            "--options",
            r#"{"raster":"raw"}"#,
        ],
    );
    cli(
        root,
        &[
            "trace",
            "seq.roto",
            "--id",
            "curve",
            "--revision",
            "2",
            "--raster",
            "soft",
            "--points",
            "32",
            "--mute-raster",
        ],
    );
    let doc: Value = serde_json::from_slice(&fs::read(root.join("seq.roto")).unwrap()).unwrap();
    assert_eq!(doc["source"], "plate.%04d.png");
    assert!(
        doc["rasters"][0]["source"]
            .as_str()
            .unwrap()
            .starts_with(".rotoisfun")
    );
    assert_eq!(doc["rasters"][0]["enabled"], false);
    assert_eq!(doc["rasters"][1]["enabled"], false);
    assert_eq!(doc["shapes"][0]["keys"].as_object().unwrap().len(), 3);
    cli(
        root,
        &["render", "seq.roto", "--output", "plates", "--samples", "4"],
    );
    let image = image::open(root.join("plates/matte.1001.png"))
        .unwrap()
        .into_rgba16();
    assert_eq!(image.get_pixel(20, 25)[3], 65535);
    assert_eq!(image.get_pixel(70, 23)[3], 0);
    assert_eq!(cli(root, &["qc", "seq.roto"])["flag_count"], 0);
}

#[test]
fn native_mcp_stdio_roundtrip() {
    let dir = tempdir().unwrap();
    let mut child = Command::new(BIN)
        .args(["mcp", "--root"])
        .arg(dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap());
    let mut send = |req: Value| {
        writeln!(input, "{req}").unwrap();
    };
    let mut read = || {
        let mut line = String::new();
        assert_ne!(output.read_line(&mut line).unwrap(), 0);
        serde_json::from_str::<Value>(&line).unwrap()
    };
    send(
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"integration","version":"1"}}}),
    );
    assert_eq!(read()["result"]["serverInfo"]["name"], "rotoisfun");
    send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
    send(json!({"jsonrpc":"2.0","method":"tools/list","id":2}));
    let tools = read()["result"]["tools"].clone();
    assert!(
        tools
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["name"] == "apply")
    );
    let request = |id: i32, name: &str, args: Value| json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":args}});
    for i in 3..11 {
        send(request(
            i,
            "init",
            json!({"project":format!("{i}.roto"),"width":64,"height":48}),
        ));
    }
    for _ in 3..11 {
        assert_eq!(read()["result"]["structuredContent"]["revision"], 0)
    }
    send(request(
        11,
        "apply",
        json!({"project":"3.roto","revision":0,"edits":[{"op":"put","shape":{"id":"a","keys":{"1":{"points":[{"p":[0,0]},{"p":[3,4]},{"p":[6,2]}]}}}}]}),
    ));
    assert_eq!(read()["result"]["structuredContent"]["revision"], 1);
    send(request(
        12,
        "preview",
        json!({"project":"3.roto","view":"alpha","frame":1}),
    ));
    assert_eq!(read()["result"]["content"][1]["mimeType"], "image/png");
    send(request(13, "inspect", json!({"project":"../escape.roto"})));
    let denied = read();
    assert_eq!(denied["result"]["isError"], true);
    assert!(denied.to_string().contains("outside MCP root"));
    send(request(
        14,
        "export",
        json!({"project":"3.roto","channel":"main","output":"edited.mask"}),
    ));
    assert_eq!(read()["result"]["structuredContent"]["gmask"]["splines"], 1);
    let setup = fs::read_to_string(dir.path().join("edited.mask")).unwrap();
    assert!(setup.starts_with("Module Mask\n") && setup.contains("Node GMask\n"));
    // A one-frame excursion is visible to an agent, and a checked delivery
    // remains unpublished until the offending motion is corrected.
    send(request(
        15,
        "init",
        json!({"project":"track.roto","width":64,"height":48,"last":3}),
    ));
    assert_eq!(read()["result"]["structuredContent"]["revision"], 0);
    let pose = |frame, x| {
        json!({"op":"polygon","id":"patch","frame":frame,
        "points":[[x,10],[x+10,10],[x+10,20],[x,20]]})
    };
    send(request(
        16,
        "apply",
        json!({"project":"track.roto","revision":0,
        "edits":[pose(1,10),pose(2,11),pose(3,10)]}),
    ));
    assert_eq!(read()["result"]["structuredContent"]["revision"], 1);
    send(request(17, "qc", json!({"project":"track.roto"})));
    assert_eq!(
        read()["result"]["structuredContent"]["temporal"]["first_flag"]["frame"],
        2
    );
    let render = json!({"project":"track.roto","output":"checked","check_temporal":true});
    send(request(18, "render", render.clone()));
    assert_eq!(read()["result"]["isError"], true);
    assert!(!dir.path().join("checked").exists());
    send(request(
        19,
        "apply",
        json!({"project":"track.roto","revision":1,
        "edits":[{"op":"stabilize","id":"patch","first":1,"last":3,"max_shift":1,"strength":1}]}),
    ));
    assert_eq!(read()["result"]["structuredContent"]["revision"], 2);
    send(request(20, "render", render));
    assert_eq!(
        read()["result"]["structuredContent"]["temporally_checked"],
        json!(["alpha"])
    );
    assert!(dir.path().join("checked/matte.0002.png").is_file());
    drop(input);
    assert!(child.wait().unwrap().success());
}
#[test]
fn movie_index_and_frame_rate() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        return;
    }
    let temp = tempdir().unwrap();
    let root = temp.path();
    let status = Command::new("ffmpeg")
        .current_dir(root)
        .args([
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=96x64:rate=25:duration=0.2",
            "-c:v",
            "mpeg4",
            "test.mp4",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let init = cli(
        root,
        &[
            "init",
            "test.roto",
            "--source",
            "test.mp4",
            "--first",
            "1001",
        ],
    );
    assert_eq!(init["last"], 1005);
    assert_eq!(init["fps"], 25.);
    let qc = cli(root, &["qc", "test.roto"]);
    assert_eq!(qc["flag_count"], 5);
    for f in ["1001", "1005"] {
        cli(
            root,
            &[
                "preview",
                "test.roto",
                "--frame",
                f,
                "--view",
                "plate",
                "--output",
                &format!("{f}.png"),
            ],
        );
    }
    assert_ne!(
        fs::read(root.join("1001.png")).unwrap(),
        fs::read(root.join("1005.png")).unwrap()
    );
}
