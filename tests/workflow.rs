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
fn model_catalog_scopes_research_and_links_weights_only_on_hugging_face() {
    let dir = tempdir().unwrap();
    let catalog = cli(dir.path(), &["models"]);
    assert_eq!(catalog["research_only"], true);
    assert!(
        catalog["license_notice"]
            .as_str()
            .unwrap()
            .contains("noncommercial research")
    );
    for rows in catalog
        .as_object()
        .unwrap()
        .values()
        .filter_map(Value::as_array)
    {
        for row in rows {
            for field in ["weights", "safetensors", "fov", "landmarks"] {
                if let Some(value) = row.get(field) {
                    let url = reqwest::Url::parse(value.as_str().unwrap()).unwrap();
                    assert_eq!(url.scheme(), "https");
                    assert_eq!(url.host_str(), Some("huggingface.co"));
                }
            }
        }
    }
    let scenes = catalog["video_scene_models"].as_array().unwrap();
    for (name, owner) in [
        ("4danything", "ncc2/4DAnything"),
        ("vggt-omega", "facebook/VGGT-Omega"),
        ("sam-3d-objects", "facebook/sam-3d-objects"),
    ] {
        let model = scenes.iter().find(|row| row["name"] == name).unwrap();
        let card = format!("https://huggingface.co/{owner}");
        assert_eq!(model["weights"], card);
        assert!(
            model["license"]
                .as_str()
                .unwrap()
                .starts_with(&format!("{card}/"))
        );
    }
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
        .split("## Inspect and edit")
        .nth(1)
        .unwrap()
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
    let init = read();
    assert_eq!(init["result"]["serverInfo"]["name"], "rotoisfun");
    assert!(
        init["result"]["instructions"]
            .as_str()
            .unwrap()
            .contains("noncommercial research only")
    );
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
    // Exercise the same public stdio surface an agent uses. A moving texture
    // disappears at frame 5. The final frame must never acquire a guessed key.
    let tool = |name: &str| {
        tools
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == name)
            .unwrap()
    };
    assert!(tool("track")["inputSchema"]["properties"]["method"].is_object());
    assert!(tool("track_points")["inputSchema"]["properties"]["points"].is_object());
    for (name, field, strength) in [("denoise", "clean_source", 0.75), ("regrain", "mask", 1.0)] {
        let schema = cli(dir.path(), &["schema", name]);
        let properties = &schema["properties"];
        assert!(properties[field].is_object());
        assert_eq!(properties["strength"]["default"], strength);
        for method in [name.to_owned(), format!("submit_{name}")] {
            assert_eq!(tool(&method)["inputSchema"]["properties"], *properties);
        }
    }
    // Validate the flattened sequence arguments and rejection of extra fields
    // without requiring a Python environment or decoding a source.
    for (name, mut args) in [
        (
            "denoise",
            json!({"domain":"graded","input_space":"Rec.709","method":"paired","clean_source":"clean.####.exr"}),
        ),
        ("regrain", json!({"residual":"residual.####.exr"})),
    ] {
        args["source"] = json!("plate.####.exr");
        args["first"] = json!(1001);
        args["last"] = json!(1002);
        args["output"] = json!("../bad-output");
        send(request(100, name, args.clone()));
        assert!(read().to_string().contains("outside MCP root"));
        args["action"] = json!("unexpected");
        send(request(101, name, args));
        assert!(read().to_string().contains("unknown field"));
    }
    send(request(21, "trackers", json!({})));
    let capabilities = read()["result"]["structuredContent"].clone();
    assert_eq!(capabilities["native"], true);
    assert!(capabilities["methods"]["planar"].is_string());
    for f in 1..=5 {
        let image = image::GrayImage::from_fn(192, 144, |x, y| {
            let x = x as f32 - 3. * f as f32;
            let y = y as f32 + f as f32;
            let v = 125.
                + 45. * (x * 0.52 + y * 0.08).sin()
                + 38. * (y * 0.45 - x * 0.13).cos()
                + 30. * (y * 0.21 + x * 0.14).sin();
            image::Luma([if f == 5 { 0 } else { v as u8 }])
        });
        image
            .save(dir.path().join(format!("motion.{f}.png")))
            .unwrap();
    }
    let posed =
        |x: i32| json!({"points":[{"p":[x,32]},{"p":[x+98,32]},{"p":[x+98,108]},{"p":[x,108]}]});
    let source = json!({"version":1,"revision":0,"width":192,"height":144,"fps":24,"first":1,"last":5,
       "source":"motion.#.png","shapes":[
           {"id":"badge","keys":{"1":posed(40)}},
           {"id":"surface","enabled":false,"keys":{"1":posed(38)}},
           {"id":"cover","enabled":false,"keys":{"1":posed(38)}}]});
    let file = dir.path().join("motion.roto");
    fs::write(&file, source.to_string()).unwrap();
    send(request(
        22,
        "track_points",
        json!({"project":"motion.roto","from":1,"to":5,"search":32,"points":[[96,72],[126,78]]}),
    ));
    let points = read()["result"]["structuredContent"].clone();
    assert_eq!(points["first_lost"], json!([5, 5]), "{points}");
    assert!(
        (points["samples"][3]["points"][0][0].as_f64().unwrap() - 105.).abs() < 0.1,
        "{points}"
    );
    assert_eq!(points["samples"][4]["points"], json!([null, null]));
    let mut args = json!({"project":"motion.roto","id":"badge","from":1,"to":4,
        "method":"auto","region":"surface","revision":0,"dry_run":true,"detail":true,"preview_frame":3});
    send(request(23, "track", args.clone()));
    let response = read();
    assert_eq!(
        response["result"]["content"][1]["mimeType"], "image/png",
        "{response}"
    );
    let dry = response["result"]["structuredContent"].clone();
    assert_eq!(dry["preview"]["frame"], 3);
    assert_eq!(dry["preview"]["size"], json!([192, 144]));
    args.as_object_mut().unwrap().remove("preview_frame");
    assert_eq!(dry["written"], 0, "{dry}");
    assert_eq!(dry["proposed"], 3);
    assert_eq!(dry["scores"][0]["model"], "similarity");
    assert_eq!(dry["revision"], 0);
    args["exclude"] = json!(["cover"]);
    send(request(24, "track", args.clone()));
    let excluded = read()["result"]["structuredContent"].clone();
    assert_eq!(excluded["reached"], 1, "{excluded}");
    assert_eq!(excluded["stopped"]["frame"], 2);
    args["exclude"] = json!([]);
    args["dry_run"] = json!(false);
    args["strict"] = json!(true);
    args["to"] = json!(5);
    send(request(25, "track", args.clone()));
    let strict = read()["result"]["structuredContent"].clone();
    assert_eq!(strict["stopped"]["frame"], 5, "{strict}");
    assert_eq!(strict["withheld"], true);
    assert_eq!(strict["proposed"], 3);
    assert_eq!(strict["written"], 0);
    assert_eq!(fs::read_to_string(&file).unwrap(), source.to_string());
    args["strict"] = json!(false);
    send(request(26, "track", args.clone()));
    let prefix = read()["result"]["structuredContent"].clone();
    assert_eq!(prefix["written"], 3);
    assert_eq!(prefix["revision"], 1);
    let output: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    assert_eq!(output["shapes"][0]["keys"].as_object().unwrap().len(), 4);
    assert_eq!(output["shapes"][1]["keys"].as_object().unwrap().len(), 1);
    send(request(27, "track", args));
    assert!(
        read()["result"]["structuredContent"]["error"]
            .as_str()
            .unwrap()
            .contains("revision conflict")
    );
    // Independent solves from two keys. The right key has an intentional
    // correction. It must survive, with its effect shared over the interval.
    let mut between = source;
    between["shapes"][0]["keys"]["4"] = posed(52);
    fs::write(&file, between.to_string()).unwrap();
    let mut args = json!({"project":"motion.roto","id":"badge","from":4,"to":1,
        "method":"flow","backend":"patch","bidirectional":true,"revision":0});
    let mut gated = args.clone();
    gated["max_disagreement"] = json!(1.0);
    send(request(30, "track", gated));
    let refused = read()["result"]["structuredContent"].clone();
    assert_eq!(refused["written"], 0, "{refused}");
    assert_eq!(refused["withheld"], true);
    assert_eq!(refused["reverse"]["worst"][0]["id"], "badge");
    assert_eq!(fs::read_to_string(&file).unwrap(), between.to_string());
    send(request(28, "track", args.clone()));
    let solved = read()["result"]["structuredContent"].clone();
    assert_eq!(solved["written"], 2, "{solved}");
    assert_eq!(solved["reverse"]["reached"], 4);
    let output: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    let keys = &output["shapes"][0]["keys"];
    for (f, x) in [("1", 40.), ("2", 44.), ("3", 48.), ("4", 52.)] {
        assert!(
            (keys[f]["points"][0]["p"][0].as_f64().unwrap() - x).abs() < 0.25,
            "{keys}"
        );
    }
    args["to"] = json!(5);
    args["revision"] = json!(1);
    send(request(29, "track", args));
    assert_eq!(read()["result"]["isError"], true);
    // Exercise the labels from the published skill directly via stdio.
    let recipe = include_str!("../skills/rotoisfun/references/tools.md")
        .split("## Assess and plan")
        .nth(1)
        .unwrap()
        .split("```json")
        .nth(1)
        .unwrap()
        .split("```")
        .next()
        .unwrap();
    let labels: Value = serde_json::from_str(recipe).unwrap();
    send(request(30, "guide", json!({"section":"shot-planning"})));
    assert_eq!(
        read()["result"]["structuredContent"]["markdown"],
        include_str!("../skills/rotoisfun/references/shot-planning.md")
    );
    send(request(
        31,
        "init",
        json!({"project":"brief.roto","source":"motion.1.png","first":1001,"last":1080}),
    ));
    assert_eq!(read()["result"]["structuredContent"]["last"], 1080);
    send(request(
        32,
        "assess",
        json!({"project":"brief.roto","output":"review"}),
    ));
    let scan = read();
    assert_eq!(scan["result"]["structuredContent"]["frames_scanned"], 80);
    send(request(
        33,
        "assess_page",
        json!({"assessment":"review","page":7}),
    ));
    let sheet = read();
    assert_eq!(sheet["result"]["content"][1]["mimeType"], "image/png");
    assert_eq!(
        sheet["result"]["structuredContent"]["frames"][7]["frame"],
        1080
    );
    let mut plan = json!({"project":"brief.roto","assessment":"review","labels":labels});
    send(request(34, "plan", plan.clone()));
    let response = read();
    let intervals = &response["result"]["structuredContent"]["intervals"];
    assert_eq!(intervals[1]["tools"]["method"], "absent");
    assert_eq!(intervals[2]["visual"]["first"], 1035);
    plan["output"] = json!("../out-of-scope.json");
    send(request(35, "plan", plan));
    assert!(read().to_string().contains("outside MCP root"));
    send(request(
        36,
        "assess_page",
        json!({"assessment":"../review","page":1}),
    ));
    assert!(read().to_string().contains("outside MCP root"));
    assert!(tool("refine")["inputSchema"]["properties"]["recipe"].is_object());
    send(request(37, "guide", json!({"section":"refinement"})));
    assert_eq!(
        read()["result"]["structuredContent"]["markdown"],
        include_str!("../docs/refinement.md")
    );
    let recipe = json!({"project":"motion.roto","base":"main","output":"stages",
    "first":2,"last":4,"recipe":{
        "passes":[{"mode":"native","band":{"overlay":0.8}},{"mode":"native","band":{"erode":192,"dilate":192}}],
        "finish_keys":[{"frame":4,"finish":{"offset":[0.5,-0.5]}}],
        "stabilize":{},"motion_aware":true
    }});
    send(request(38, "refine", recipe.clone()));
    let response = read();
    let info = &response["result"]["structuredContent"];
    assert_eq!(info["frames"], 3, "{response}");
    assert_eq!(info["review"]["motion"]["checked_windows"], 1);
    assert_eq!(info["passes"][1]["weak_guide_count"], 3);
    assert_eq!(info["passes"][0]["overlay_project"], "pass01_overlay.roto");
    send(request(
        39,
        "preview",
        json!({"project":"stages/pass01_overlay.roto","frame":3,"view":"plate"}),
    ));
    assert_eq!(read()["result"]["content"][1]["mimeType"], "image/png");
    // Reviewing two channels shouldn't need to read any of the other bakes.
    fs::remove_file(dir.path().join("stages/selector/matte.0003.png")).unwrap();
    send(request(
        40,
        "preview",
        json!({"project":"stages/stages.roto","frame":3,"view":"difference","channel":"pass01","compare":"stable"}),
    ));
    assert_eq!(read()["result"]["content"][1]["mimeType"], "image/png");
    let mut invalid = recipe;
    invalid["output"] = json!("../bad-refinement");
    send(request(41, "refine", invalid));
    assert!(read().to_string().contains("outside MCP root"));
    let hardware = cli(dir.path(), &["guide", "hardware"]);
    assert_eq!(hardware["section"], "hardware");
    assert_eq!(hardware["markdown"], include_str!("../docs/hardware.md"));
    send(request(42, "guide", json!({"section":"hardware"})));
    assert_eq!(read()["result"]["structuredContent"], hardware);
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
    let assessment = cli(root, &["assess", "test.roto", "--output", "review"]);
    assert_eq!(assessment["frames_scanned"], 5);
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
