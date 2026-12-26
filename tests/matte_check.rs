//! Exercise the real render, QC and preview paths with known split coverage.
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{Rgb, RgbImage};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Command, Stdio},
};

const BIN: &str = env!("CARGO_BIN_EXE_rotoisfun");

fn setup(dir: &Path) {
    RgbImage::from_fn(64, 48, |x, y| {
        let inside = (12..52).contains(&x) && (12..36).contains(&y);
        Rgb([if inside { 220 } else { 30 }; 3])
    })
    .save(dir.join("plate.png"))
    .unwrap();
    let rect = |id: &str, channel: &str, mode: &str, [l, t, r, b]: [u32; 4]| {
        json!({
            "id":id,"channel":channel,"mode":mode,"keys":{"1001":{"points":[
                {"p":[l,t]},{"p":[r,t]},{"p":[r,b]},{"p":[l,b]}
            ]}}
        })
    };
    let mut shapes = vec![
        rect("head", "face", "add", [12, 12, 52, 36]),
        rect("iris", "eye", "add", [28, 22, 38, 26]),
    ];
    let write = |name: &str, revision: u32, shapes: &[Value]| {
        let project = json!({"version":1,"revision":revision,"source":"plate.png","width":64,"height":48,
            "first":1001,"last":1003,"fps":24,"shapes":shapes});
        fs::write(dir.join(name), project.to_string()).unwrap();
    };
    write("ref.roto", 7, &shapes);
    shapes.push(rect("gap", "face", "subtract", [16, 16, 17, 17]));
    shapes.push(rect("speck", "face", "add", [3, 2, 5, 4]));
    write("shot.roto", 3, &shapes);
}

fn cli(dir: &Path, args: &str) -> std::process::Output {
    Command::new(BIN)
        .current_dir(dir)
        .args(args.split_ascii_whitespace())
        .output()
        .unwrap()
}

fn check_split_folders(root: &Path, report: &Value, eye_code: u16) {
    let folders = json!(["alpha", "face", "eye"]);
    assert_eq!(report["split_folders"], folders);
    assert_eq!(report["temporally_checked"], folders);
    assert_eq!(report["frames"], 3);
    for channel in ["alpha", "face", "eye"] {
        let folder = root.join(channel);
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 3);
        for f in 1001..=1003 {
            let frame = image::open(folder.join(format!("matte.{f}.png"))).unwrap();
            let plane = frame.as_luma16().expect("expected native grayscale PNG16");
            assert_eq!(plane.dimensions(), (64, 48));
            assert_eq!(plane.get_pixel(16, 16)[0], 0);
            assert_eq!(
                plane.get_pixel(30, 24)[0],
                if channel == "eye" { eye_code } else { 65535 }
            );
            assert_eq!(
                plane.get_pixel(4, 3)[0],
                if channel == "eye" { 0 } else { 65535 }
            );
        }
    }
}

#[test]
fn cli_png_splits_preserves_fractional_codes_and_blocks_an_unstable_split() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    setup(root);
    let path = root.join("shot.roto");
    let mut shot: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    shot["shapes"][1]["keys"]["1001"]["opacity"] = json!(0.375);
    fs::write(&path, shot.to_string()).unwrap();
    let result = cli(
        root,
        "render shot.roto --format png-splits --output delivered --check-temporal",
    );
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    check_split_folders(
        &root.join("delivered"),
        &serde_json::from_slice(&result.stdout).unwrap(),
        24576,
    );

    let invalid = cli(
        root,
        "render shot.roto --format png-splits --output invalid --channel eye",
    );
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("png-splits"));
    assert!(!root.join("invalid").exists());

    // A one-frame dropout of the eye is invisible in the combined alpha.
    // The full output directory must still be withheld, including frame 1001.
    let keys = &mut shot["shapes"][1]["keys"];
    keys["1003"] = keys["1001"].clone();
    keys["1002"] = keys["1001"].clone();
    keys["1002"]["opacity"] = json!(0);
    fs::write(path, shot.to_string()).unwrap();
    let blocked = cli(
        root,
        "render shot.roto --format png-splits --output blocked --check-temporal",
    );
    assert!(!blocked.status.success());
    assert!(String::from_utf8_lossy(&blocked.stderr).contains("eye at frame 1002"));
    assert!(!root.join("blocked").exists());
}

#[test]
fn cli_all_channels_detects_known_defects_against_reference() {
    let dir = tempfile::tempdir().unwrap();
    setup(dir.path());
    let run = |args: &str| cli(dir.path(), args);
    let result =
        run("matte-check shot.roto --all --reference ref.roto --small-pixels 4 --plate-edges");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["reference_revision"], 7);
    assert_eq!(report["frames"], 3);
    let channels = &report["channels"];
    assert_eq!(channels.as_object().unwrap().len(), 3);
    assert_eq!(channels["eye"]["comparison"]["metrics"]["iou"]["min"], 1.);
    for name in ["alpha", "face"] {
        let channel = &channels[name];
        assert!(channel.get("frames").is_none());
        let spatial = &channel["spatial"];
        assert_eq!(spatial["metrics"]["core_pixels"]["mean"], 963.);
        assert_eq!(
            spatial["examples"]["pinholes"]["value"][0]["xy"],
            json!([16, 16])
        );
        assert_eq!(spatial["examples"]["islands"]["value"][0]["pixels"], 4);
        assert_eq!(
            channel["comparison"]["metrics"]["missing_pixels"]["mean"],
            1.
        );
        assert_eq!(channel["comparison"]["metrics"]["extra_pixels"]["mean"], 4.);
        assert_eq!(
            channel["comparison"]["examples"]["extra_pixels"]["value"],
            json!([3, 2])
        );
        assert_eq!(
            channel["comparison"]["examples"]["missing_pixels"]["value"],
            json!([16, 16])
        );
        assert_eq!(
            channel["alignment"]["metrics"]["median_offset_px"]["max"],
            0.
        );
        assert_eq!(channel["temporal"]["checked_windows"], 1);
    }
    let compact = run("matte-check shot.roto --all --reference ref.roto --compact");
    let summary: Value = serde_json::from_slice(&compact.stdout).unwrap();
    assert!(compact.stdout.len() < result.stdout.len() / 3);
    assert_eq!(
        summary["channels"]["face"]["spatial"]["pinholes"]["frame"],
        1001
    );
    assert_eq!(
        summary["channels"]["face"]["comparison"]["extra_pixels"]["max"],
        4.
    );
    assert!(
        !run("matte-check shot.roto --compact --detail")
            .status
            .success()
    );
    assert!(
        !run("matte-check shot.roto --all --channel eye")
            .status
            .success()
    );
    let split =
        run("preview shot.roto --frame 1001 --crop 0 0 10 2 --view split --output wipe.png");
    assert!(split.status.success());
    let wipe = image::open(dir.path().join("wipe.png")).unwrap().to_rgb8();
    assert_eq!(wipe.get_pixel(4, 0).0, [30; 3]);
    assert_eq!(wipe.get_pixel(5, 0).0, [255, 0, 175]);
    let bad_crop =
        run("preview shot.roto --frame 1001 --crop 4294967295 0 4 4 --output invalid.png");
    assert!(!bad_crop.status.success());
    assert!(!dir.path().join("invalid.png").exists());
}

#[test]
fn stdio_single_frame_split_comparison_and_crop_respect_root() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("allowed");
    fs::create_dir(&root).unwrap();
    setup(&root);
    fs::copy(root.join("ref.roto"), dir.path().join("outside.roto")).unwrap();
    let before = fs::read(root.join("shot.roto")).unwrap();
    let mut server = Command::new(BIN)
        .args(["mcp", "--root"])
        .arg(&root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = server.stdin.take().unwrap();
    let mut output = BufReader::new(server.stdout.take().unwrap()).lines();
    let mut send = |msg: Value| writeln!(input, "{msg}").unwrap();
    let mut read = || serde_json::from_str::<Value>(&output.next().unwrap().unwrap()).unwrap();
    send(
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{
        "protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"qc","version":"1"}}}),
    );
    assert!(read()["result"].is_object());
    send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
    let mut call = |id: u32, name: &str, args: Value| {
        send(
            json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":args}}),
        );
        read()["result"].take()
    };
    let report = call(
        2,
        "matte_check",
        json!({"project":"shot.roto","first":1002,"last":1002,"channel":"eye","compare":"face"}),
    );
    let frame = &report["structuredContent"]["channels"]["eye"]["frames"][0];
    assert_eq!(frame["frame"], 1002, "{report}");
    assert_eq!(frame["comparison"]["extra_pixels"], 0.);
    assert_eq!(frame["comparison"]["overlap_pixels"], 40.);
    assert_eq!(frame["comparison"]["missing_pixels"], 923.);
    let preview = call(
        3,
        "preview",
        json!({"project":"shot.roto","frame":1002,"view":"difference",
        "channel":"face","reference":"ref.roto","crop":[8,8,32,20],"max":16}),
    );
    let meta: Value =
        serde_json::from_str(preview["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(meta["to_plate_origin"], json!([8, 8]));
    assert_eq!(meta["to_plate_scale"], json!([2., 2.]));
    assert_eq!(meta["size"], json!([16, 10]));
    assert_eq!(meta["reference_revision"], 7);
    assert_eq!(preview["content"][1]["mimeType"], "image/png");
    let png = STANDARD
        .decode(preview["content"][1]["data"].as_str().unwrap())
        .unwrap();
    let rgb = image::load_from_memory(&png).unwrap().to_rgb8();
    assert_eq!(rgb.dimensions(), (16, 10));
    // The gap at (16,16) maps to (4,4). The other defect is outside this crop.
    let colored: Vec<_> = rgb
        .enumerate_pixels()
        .filter_map(|(x, y, p)| (p[0] != p[2]).then_some((x, y)))
        .collect();
    assert_eq!(colored, [(4, 4)]);
    let denied = call(
        4,
        "matte_check",
        json!({"project":"shot.roto","reference":"../outside.roto"}),
    );
    assert_eq!(denied["isError"], true);
    assert!(denied.to_string().contains("outside MCP root"));
    let output = call(
        5,
        "render",
        json!({"project":"shot.roto","format":"png-splits","output":"delivered","check_temporal":true}),
    );
    check_split_folders(&root.join("delivered"), &output["structuredContent"], 65535);
    let invalid = call(
        6,
        "render",
        json!({"project":"shot.roto","format":"png-splits","output":"invalid","channel":"eye"}),
    );
    assert_eq!(invalid["isError"], true);
    assert!(invalid.to_string().contains("png-splits"));
    assert!(!root.join("invalid").exists());
    drop(input);
    assert!(server.wait().unwrap().success());
    assert_eq!(fs::read(root.join("shot.roto")).unwrap(), before);
}
