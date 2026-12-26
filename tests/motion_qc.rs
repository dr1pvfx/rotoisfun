//! Plate-backed checks on known motion and a synthetic alpha-only defect.
use image::{ImageBuffer, Luma, Rgb, RgbImage};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Command, Output, Stdio},
};

const BIN: &str = env!("CARGO_BIN_EXE_rotoisfun");
const W: u32 = 144;
const H: u32 = 112;
type Plane = ImageBuffer<Luma<u16>, Vec<u16>>;

#[derive(Clone, Copy)]
enum Scene {
    Pulse,
    Crossing,
    Motion,
    Flat,
}

fn fixture(dir: &Path, scene: Scene) {
    // A wide, fixed opaque frame keeps centroid translation near zero.
    // The local texture moves with a narrow flyaway only in the motion test.
    for n in 1001..=1003 {
        let moving = matches!(scene, Scene::Motion) && n == 1002;
        let u = |x: u32, y: u32| {
            if moving && (38..106).contains(&x) && (20..92).contains(&y) {
                x - 3
            } else {
                x
            }
        };
        let strand = |x: u32, y: u32| (48..64).contains(&y) && matches!(u(x, y), 68..=75 | 78);
        RgbImage::from_fn(W, H, |x, y| {
            if matches!(scene, Scene::Flat) {
                return Rgb([120; 3]);
            }
            let i = u(x, y) + y * W;
            let hash =
                i.wrapping_mul(2_654_435_761) ^ i.wrapping_mul(2_246_822_519).rotate_left(11);
            let ink = if strand(x, y) { 32 } else { 148 };
            Rgb([ink + (hash >> 26) as u8; 3])
        })
        .save(dir.join(format!("plate.{n}.png")))
        .unwrap();
        Plane::from_fn(W, H, |x, y| {
            let alpha = if strand(x, y) {
                if u(x, y) == 78 {
                    45123 // One-pixel strand with constant fractional coverage.
                } else if n == 1002 && matches!(scene, Scene::Crossing | Scene::Flat) {
                    52428 // A soft patch jumps to 80%, crossing the 50% contour.
                } else if n == 1002 && matches!(scene, Scene::Pulse) {
                    9830 // Alpha pulses down to 15%.
                } else {
                    26214 // Nominal alpha is 40%.
                }
            } else if (8..136).contains(&x)
                && (8..104).contains(&y)
                && !((44..100).contains(&x) && (32..80).contains(&y))
            {
                65535
            } else {
                0
            };
            Luma([alpha])
        })
        .save(dir.join(format!("hair.{n}.png")))
        .unwrap();
    }
    let project = json!({"version":1,"revision":7,"width":W,"height":H,"fps":25,"first":1001,"last":1003,
        "source":"plate.####.png","rasters":[{"id":"strand","channel":"hair","source":"hair.####.png",
        "first":1001,"last":1003,"component":"luma"}]});
    fs::write(dir.join("shot.roto"), project.to_string()).unwrap();
}

fn run(root: &Path, args: &str) -> Output {
    Command::new(BIN)
        .current_dir(root)
        .args(["qc", "shot.roto", "--channel", "hair"])
        .args(args.split_ascii_whitespace())
        .output()
        .unwrap()
}

fn success(root: &Path, args: &str) -> Value {
    let out = run(root, args);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

fn gray(root: &Path, prefix: &str, n: i32) -> Plane {
    let path = root.join(format!("{prefix}.{n}.png"));
    let decoded = image::open(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    let plane = decoded.as_luma16().expect("expected grayscale PNG16");
    assert_eq!(plane.dimensions(), (W, H));
    plane.clone()
}

#[test]
fn injected_pulse_is_repaired_within_cap_without_altering_originals() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fixture(root, Scene::Pulse);
    let snapshot = |file: &str| fs::read(root.join(file)).unwrap();
    let original = snapshot("shot.roto");
    let source = snapshot("hair.1002.png");
    let dry = success(root, "--motion-aware --max-correction 0.1");
    assert_eq!(dry["motion"]["suspect_jitter"], 1, "{dry}");
    assert_eq!(dry["motion"]["repair"]["written"], false);
    assert_eq!(fs::read_dir(root).unwrap().count(), 7);
    let report = success(root, "--repair-output fixed --max-correction 0.1");
    assert_eq!(
        report["motion"]["first_events"],
        dry["motion"]["first_events"]
    );
    let repair = &report["motion"]["repair"];
    assert_eq!(repair["written"], true);
    assert_eq!(repair["changed_frames"], 1);
    assert_eq!(repair["first_changes"][0]["frame"], 1002);
    assert_eq!(snapshot("shot.roto"), original);
    assert_eq!(snapshot("hair.1002.png"), source);
    let before = gray(root, "hair", 1002);
    let after = gray(root, "fixed/matte", 1002);
    let reference = gray(root, "hair", 1001);
    assert_eq!(gray(root, "fixed/matte", 1001), reference);
    assert_eq!(gray(root, "fixed/matte", 1003), reference);
    assert_eq!(after.get_pixel(78, 56)[0], 45123);
    let mut changed = 0;
    for ((&a, &b), &want) in before.iter().zip(after.iter()).zip(reference.iter()) {
        if a != b {
            assert!(a.abs_diff(b) <= 6554, "exceeded alpha cap");
            assert!(
                b.abs_diff(want) < a.abs_diff(want),
                "introduced error or lost detail"
            );
            changed += 1;
        }
    }
    assert!(changed >= 64, "{report}");
    assert_eq!(repair["changed_pixels"], changed);
}

#[test]
fn crossing_the_contour_requires_opt_in_and_coherent_support() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fixture(root, Scene::Crossing);
    let reference = gray(root, "hair", 1001);
    let input = gray(root, "hair", 1002);
    let plain = success(root, "--repair-output locked --max-correction 0.55");
    let locked = gray(root, "locked/matte", 1002);
    assert_eq!(plain["motion"]["repair"]["recover_detail"], false);
    assert_eq!(plain["motion"]["repair"]["contour_changes"], 0);
    let report = success(
        root,
        "--repair-output details --recover-detail --max-correction 0.55",
    );
    let restored = gray(root, "details/matte", 1002);
    let repair = &report["motion"]["repair"];
    assert_eq!(repair["recover_detail"], true);
    let mut crossings = 0;
    for (x, y, &Luma([before])) in input.enumerate_pixels() {
        let safe = locked.get_pixel(x, y)[0];
        let actual = restored.get_pixel(x, y)[0];
        let want = reference.get_pixel(x, y)[0];
        assert_eq!(safe >= 32768, before >= 32768);
        assert!(actual.abs_diff(want) <= safe.abs_diff(want));
        if actual != before {
            assert_ne!(
                before, want,
                "changed an already correct pixel at ({x}, {y})"
            );
        }
        crossings += usize::from((actual >= 32768) != (before >= 32768));
    }
    assert!(crossings >= 100, "{report}");
    assert_eq!(repair["contour_changes"], crossings);
    assert!(restored.get_pixel(72, 56)[0].abs_diff(26214) <= 1);
    assert_eq!(gray(root, "details/matte", 1001), reference);
    assert_eq!(gray(root, "details/matte", 1003), reference);
    // A single, isolated outlier lacks enough evidence to move the contour.
    let mut isolated = reference;
    isolated.put_pixel(72, 56, Luma([52428]));
    isolated.save(root.join("hair.1002.png")).unwrap();
    let report = success(
        root,
        "--repair-output isolated --recover-detail --max-correction 0.55",
    );
    assert_eq!(report["motion"]["repair"]["contour_changes"], 0);
    assert!(gray(root, "isolated/matte", 1002).get_pixel(72, 56)[0] >= 32768);
}

#[test]
fn real_motion_and_untracked_input_are_not_treated_as_jitter() {
    for (scene, verdict) in [(Scene::Motion, "plate_motion"), (Scene::Flat, "uncertain")] {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fixture(root, scene);
        let report = success(
            root,
            "--motion-aware --repair-output review --recover-detail --max-correction 0.55",
        );
        assert_eq!(report["temporal"]["flag_count"], 1, "{report}");
        assert_eq!(report["motion"][verdict], 1, "{report}");
        assert_eq!(report["motion"]["repair"]["changed_pixels"], 0, "{report}");
        for n in 1001..=1003 {
            assert_eq!(gray(root, "review/matte", n), gray(root, "hair", n));
        }
    }
}

#[test]
fn blinks_and_large_coverage_transitions_stay_visible_for_review() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fixture(root, Scene::Pulse);
    for (name, code) in [("blink", 0), ("transition", 12000)] {
        let middle = Plane::from_pixel(W, H, Luma([code]));
        middle.save(root.join("hair.1002.png")).unwrap();
        let report = success(root, &format!("--repair-output {name} --recover-detail"));
        assert_eq!(report["motion"]["protected_windows"], 1, "{report}");
        assert_eq!(report["motion"]["repair"]["changed_pixels"], 0);
        assert_eq!(gray(root, &format!("{name}/matte"), 1002), middle);
        assert!(report["flag_count"].as_u64().unwrap() > 0);
    }
}

#[test]
fn invalid_requests_and_late_decode_error_never_publish_partial_results() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fixture(root, Scene::Pulse);
    fs::create_dir(root.join("taken")).unwrap();
    fs::write(root.join("taken/keep"), "existing work").unwrap();
    for args in [
        "--repair-output taken",
        "--repair-output fresh --max-correction 1.1",
        "--recover-detail",
        "--motion-aware --first 1002",
    ] {
        assert!(!run(root, args).status.success(), "{args}");
    }
    assert_eq!(
        fs::read_to_string(root.join("taken/keep")).unwrap(),
        "existing work"
    );
    fs::remove_file(root.join("plate.1003.png")).unwrap();
    let broken = run(root, "--repair-output fresh");
    assert!(!broken.status.success());
    assert!(String::from_utf8_lossy(&broken.stderr).contains("plate.1003.png"));
    let path = root.join("shot.roto");
    let mut project: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    project["source"] = Value::Null;
    fs::write(path, project.to_string()).unwrap();
    assert!(!run(root, "--repair-output fresh").status.success());
    assert!(!root.join("fresh").exists());
    assert_eq!(
        fs::read_dir(root).unwrap().count(),
        7,
        "orphan staging directory"
    );
}

#[test]
fn mcp_repair_requires_an_output_inside_the_shot_root() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("allowed");
    fs::create_dir(&root).unwrap();
    fixture(&root, Scene::Crossing);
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
        "capabilities":{},"clientInfo":{"name":"motion-qc","version":"1"}}}),
    );
    assert!(read()["result"].is_object());
    send(json!({"jsonrpc":"2.0","method":"notifications/initialized"}));
    let mut call = |id: u32, path: &str| {
        send(
            json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":"qc",
            "arguments":{"project":"shot.roto","channel":"hair","motion_aware":true,
                "max_correction":0.55,"recover_detail":true,"repair_output":path}}}),
        );
        read()["result"].take()
    };
    let denied = call(2, "../escape");
    assert_eq!(denied["isError"], true);
    assert!(denied.to_string().contains("outside MCP root"));
    assert!(!dir.path().join("escape").exists());
    let result = call(3, "approved");
    assert_eq!(
        result["structuredContent"]["motion"]["suspect_jitter"], 1,
        "{result}"
    );
    assert_eq!(
        result["structuredContent"]["motion"]["repair"]["recover_detail"],
        true
    );
    assert!(gray(&root, "approved/matte", 1002).get_pixel(72, 56)[0].abs_diff(26214) <= 1);
    drop(input);
    assert!(child.wait().unwrap().success());
}
