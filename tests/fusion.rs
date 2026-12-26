//! End-to-end tests for selector/detail fusion including MCP and delivery safety.
use image::{ImageBuffer, Luma, Rgb, RgbImage};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Command, Output, Stdio},
};
const BIN: &str = env!("CARGO_BIN_EXE_rotoisfun");
const W: u32 = 64;
const H: u32 = 32;
type Plane = ImageBuffer<Luma<u16>, Vec<u16>>;

fn fixture(dir: &Path) {
    // A selector with a clean vertical edge, a soft matte with a finer edge
    // and a one-pixel flyaway. Include a hole and a speck well outside the band.
    let mut rasters = vec![];
    for name in ["selection", "hair", "other", "trust", "solid", "occluder"] {
        Plane::from_fn(W, H, |x, y| {
            let inside = if x >= 32 { 65535 } else { 0 };
            Luma([match name {
                "selection" => inside,
                "hair" => match x {
                    4 => 65535,
                    28 => 10001,
                    31 => 19661,
                    32 => 45874,
                    60 => 0,
                    _ => inside,
                },
                "other" if x == 28 => 8000,
                "other" => inside,
                "trust" if y == 1 => 0,
                "trust" if y == 2 => 32768,
                "trust" => 65535,
                "solid" if x == 18 || x == 20 => 65535,
                "occluder" if x == 18 => 65535,
                "occluder" if x == 51 => 32768,
                _ => 0,
            }])
        })
        .save(dir.join(format!("{name}.png")))
        .unwrap();
        rasters.push(json!({"id":name,"channel":name,"first":1001,"last":1003,"source":format!("{name}.png"),"component":"luma"}));
    }
    fs::write(
        dir.join("shot.roto"),
        json!({"version":1,"revision":3,"width":W,"height":H,"fps":25,
        "first":1001,"last":1003,"rasters":rasters})
        .to_string(),
    )
    .unwrap();
}

fn read(root: &Path, file: &str) -> Value {
    serde_json::from_slice(&fs::read(root.join(file)).unwrap()).unwrap()
}
fn plane(root: &Path, file: &str) -> Plane {
    let im = image::open(root.join(file)).unwrap();
    im.as_luma16().unwrap().clone()
}
fn run(root: &Path, args: &str) -> Output {
    Command::new(BIN)
        .current_dir(root)
        .args(args.split_ascii_whitespace())
        .output()
        .unwrap()
}
fn ok(root: &Path, args: &str) -> Value {
    let output = run(root, args);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn keep_details_in_band_and_block_distant_leaks_and_interior_holes() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fixture(root);
    let source = fs::read(root.join("shot.roto")).unwrap();
    let report = ok(
        root,
        "fuse shot.roto --base selection --detail hair --output take",
    );
    assert_eq!(report["qc"]["temporal"]["checked_windows"], 1);
    assert_eq!(report["qc"]["flag_count"], 0);
    assert_eq!(report["changed_pixels"], 3 * H * 3);
    assert_eq!(report["plate_refinement"], false);
    assert_eq!(report["peak_disagreement"]["frame"], 1001);
    assert_eq!(report["review_tile"]["crop"], json!([0, 0, 32, 32]));
    assert_eq!(report["review_tile"]["pixels"], 2 * H);
    assert_eq!(report["revision"], 3);
    assert_eq!(report, read(root, "take/fusion.json"));
    assert_eq!(source, fs::read(root.join("shot.roto")).unwrap());
    for n in 1001..=1003 {
        let matte = plane(root, &format!("take/matte.{n}.png"));
        let difference = plane(root, &format!("take/disagreement.{n}.png"));
        let detail = plane(root, "hair.png");
        let base = plane(root, "selection.png");
        for (x, y, v) in matte.enumerate_pixels() {
            let expected = if [28, 31, 32].contains(&x) {
                &detail
            } else {
                &base
            };
            assert_eq!(v, expected.get_pixel(x, y), "{x},{y}");
            assert_eq!(
                difference.get_pixel(x, y)[0],
                base.get_pixel(x, y)[0].abs_diff(detail.get_pixel(x, y)[0])
            );
        }
    }
    let take = read(root, "take/fused.roto");
    assert_eq!(take["revision"], 0);
    assert_eq!(take["rasters"].as_array().unwrap().len(), 1);
    assert_eq!(take["rasters"][0]["source"], "matte.####.png");
    assert_eq!(take["rasters"][0]["component"], "luma");
    ok(
        root,
        "render take/fused.roto --output review --format png-splits",
    );
    assert_eq!(
        plane(root, "review/alpha/matte.1001.png"),
        plane(root, "take/matte.1001.png")
    );
}

#[test]
fn make_an_asymmetric_trimap_from_a_single_channel_and_animate_the_core() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fixture(root);
    let mut p = read(root, "shot.roto");
    p["shapes"] = json!([{"id":"paint","channel":"paint","start":1002,"end":1002,
        "keys":{"1002":{"points":[{"p":[4,4]},{"p":[14,4]},{"p":[14,14]},{"p":[4,14]}]}}}]);
    fs::write(root.join("shot.roto"), p.to_string()).unwrap();
    let r = ok(
        root,
        "fuse shot.roto --base selection --core paint --trimap-only --output prep --erode 2 --dilate 5",
    );
    assert_eq!(r["unknown_pixels"], 7 * H * 3);
    assert!(r.get("project").is_none());
    assert!(!root.join("prep/matte.1001.png").exists());
    for f in 1001..=1003 {
        let im = image::open(root.join(format!("prep/trimap.{f}.png"))).unwrap();
        let mask = im.as_luma8().unwrap();
        for x in 0..W {
            assert_eq!(
                mask.get_pixel(x, 20)[0],
                match x {
                    0..27 => 0,
                    27..34 => 128,
                    _ => 255,
                }
            );
        }
        assert_eq!(mask.get_pixel(9, 9)[0], if f == 1002 { 255 } else { 0 });
    }
    ok(
        root,
        "fuse shot.roto --base selection --detail hair --core paint --output result",
    );
    assert_eq!(
        plane(root, "result/matte.1002.png").get_pixel(9, 9)[0],
        65535
    );
    assert_eq!(plane(root, "result/matte.1003.png").get_pixel(9, 9)[0], 0);
}

#[test]
fn artist_masks_and_confidence_override_automatic_fusion_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fixture(root);
    let r = ok(
        root,
        "fuse shot.roto --base selection --detail hair --support other --confidence trust --core solid --holdout occluder --output pass --first 1002 --last 1002",
    );
    let alpha = plane(root, "pass/matte.1002.png");
    assert_eq!(alpha.get_pixel(18, 0)[0], 0);
    assert_eq!(alpha.get_pixel(20, 0)[0], 65535);
    assert_eq!(alpha.get_pixel(51, 0)[0], 32767);
    assert_eq!(alpha.get_pixel(28, 0)[0], 10001);
    assert_eq!(alpha.get_pixel(28, 1)[0], 0);
    assert_eq!(alpha.get_pixel(28, 2)[0], 5001);
    assert!(alpha.get_pixel(31, 0)[0] < 19661 && alpha.get_pixel(31, 0)[0] > 0);
    assert_eq!(r["core_holdout_overlap_pixels"], H);
    assert_eq!(r["frames"], 1);
    let review = read(root, "pass/fused.roto");
    assert_eq!(review["first"], 1001);
    assert_eq!(review["last"], 1002);
    assert_eq!(review["rasters"][0]["first"], 1002);
    assert!(!root.join("pass/matte.1001.png").exists());
    assert!(!root.join("pass/matte.1003.png").exists());
}

#[test]
fn plate_projection_is_capped_and_rejects_unrelated_or_low_contrast_colors() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fixture(root);
    let mut p = read(root, "shot.roto");
    p["source"] = json!("plate.####.png");
    fs::write(root.join("shot.roto"), p.to_string()).unwrap();
    for n in 1001..=1003 {
        RgbImage::from_fn(W, H, |x, _| {
            Rgb(match (n, x) {
                (1003, _) => [135; 3],
                (1002, 31) => [240, 10, 20],
                (_, 31) => [120; 3],
                (_, 32..) => [220; 3],
                _ => [20; 3],
            })
        })
        .save(root.join(format!("plate.{n}.png")))
        .unwrap();
    }
    let report = ok(
        root,
        "fuse shot.roto --base selection --detail hair --refine 0.1 --output pass",
    );
    assert!(report["refined_pixels"].as_u64().unwrap() > 0);
    let x = plane(root, "pass/matte.1001.png").get_pixel(31, 15)[0];
    assert!(x.abs_diff(26214) <= 1);
    for f in [1002, 1003] {
        assert_eq!(
            plane(root, &format!("pass/matte.{f}.png")).get_pixel(31, 15)[0],
            19661
        );
    }
    let unrefined = ok(
        root,
        "fuse shot.roto --base selection --detail hair --output masks",
    );
    assert_eq!(unrefined["refined_pixels"], 0);
    assert_eq!(unrefined["plate_refinement"], false);
    assert_eq!(
        plane(root, "masks/matte.1001.png").get_pixel(31, 15)[0],
        19661
    );
}

#[test]
fn a_blank_detail_frame_falls_back_to_the_selector_and_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fixture(root);
    Plane::new(W, H).save(root.join("hair.png")).unwrap();
    let report = ok(
        root,
        "fuse shot.roto --base selection --detail hair --output pass",
    );
    assert_eq!(report["first_detail_dropouts"], json!([1001, 1002, 1003]));
    Plane::from_pixel(W, H, Luma([65535]))
        .save(root.join("hair.png"))
        .unwrap();
    let flash = ok(
        root,
        "fuse shot.roto --base selection --detail hair --output flash",
    );
    assert_eq!(flash["detail_dropouts"], 3);
    assert_eq!(
        plane(root, "flash/matte.1001.png"),
        plane(root, "selection.png")
    );
    assert_eq!(
        plane(root, "pass/matte.1002.png"),
        plane(root, "selection.png")
    );
}

#[test]
fn invalid_options_or_late_decode_failure_never_publish_a_partial_sequence() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fixture(root);
    fs::create_dir(root.join("used")).unwrap();
    fs::write(root.join("used/keep"), "existing work").unwrap();
    for args in [
        "--detail hair --output used",
        "--output bad",
        "--detail selection --output bad",
        "--detail unavailable --output bad",
        "--detail hair --trimap-only --output bad",
        "--detail hair --holdout alpha --output bad",
        "--detail hair --erode 513 --output bad",
        "--detail hair --refine 1 --output bad",
        "--detail hair --first 1004 --output bad",
    ] {
        assert!(
            !run(root, &format!("fuse shot.roto --base selection {args}"))
                .status
                .success(),
            "{args}"
        );
    }
    assert_eq!(
        fs::read_to_string(root.join("used/keep")).unwrap(),
        "existing work"
    );
    let mut p = read(root, "shot.roto");
    p["rasters"][1]["source"] = json!("missing.####.png");
    fs::write(root.join("shot.roto"), p.to_string()).unwrap();
    fs::copy(root.join("hair.png"), root.join("missing.1001.png")).unwrap();
    let count = fs::read_dir(root).unwrap().count();
    let res = run(
        root,
        "fuse shot.roto --base selection --detail hair --output bad",
    );
    assert!(!res.status.success());
    assert!(String::from_utf8_lossy(&res.stderr).contains("missing.1002"));
    assert!(!root.join("bad").exists());
    assert_eq!(fs::read_dir(root).unwrap().count(), count);
}

#[test]
fn stdio_fusion_matches_cli_and_respects_the_mcp_root() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("shots");
    fs::create_dir(&root).unwrap();
    fixture(&root);
    let mut child = Command::new(BIN)
        .args(["mcp", "--root"])
        .arg(&root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut send = |msg: Value| writeln!(input, "{msg}").unwrap();
    let mut read = || serde_json::from_str::<Value>(&output.next().unwrap().unwrap()).unwrap();
    send(
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18",
            "capabilities":{},"clientInfo":{"name":"fuse-test","version":"1"}}}),
    );
    assert!(read()["result"].is_object());
    send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
    let mut call = |id: u32, path: &str| {
        send(
            json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"fuse",
            "arguments":{"project":"shot.roto","base":"selection","detail":"hair","output":path}}}),
        );
        read()["result"].take()
    };
    let denied = call(2, "../escape");
    assert_eq!(denied["isError"], true);
    assert!(denied.to_string().contains("outside MCP root"));
    assert!(!dir.path().join("escape").exists());
    let result = call(3, "approved");
    let cli = ok(
        &root,
        "fuse shot.roto --base selection --detail hair --output direct",
    );
    assert_eq!(result["structuredContent"]["settings"], cli["settings"]);
    assert_eq!(
        plane(&root, "approved/matte.1001.png"),
        plane(&root, "direct/matte.1001.png")
    );
    drop(input);
    assert!(child.wait().unwrap().success());
}
