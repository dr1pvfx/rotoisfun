//! Exercise the public CLI from a numbered selector through a reloaded bake.
use image::{ImageBuffer, Luma, Rgb, RgbImage};
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

type Plane = ImageBuffer<Luma<u16>, Vec<u16>>;
const BIN: &str = env!("CARGO_BIN_EXE_rotoisfun");
const W: u32 = 96;
const H: u32 = 48;
const EDGE: u32 = 48;

fn fixture(dir: &Path, last: i32) {
    // The true plate edge is at x=48. The selector is one pixel short
    // and contains a detached dot, an enclosed hole and a border notch.
    RgbImage::from_fn(W, H, |x, _| {
        Rgb(if x < EDGE { [255, 0, 0] } else { [0, 76, 0] })
    })
    .save(dir.join("plate.png"))
    .unwrap();
    for frame in 1001..=last {
        Plane::from_fn(W, H, |x, y| {
            Luma([match (x, y) {
                (4, 3) => 65535,
                (77, 8) | (76, 0) => 0,
                (EDGE, _) if frame % 2 == 0 => 29491,
                (EDGE, _) => 19661,
                _ if x > EDGE => 65535,
                _ => 0,
            }])
        })
        .save(dir.join(format!("selector.{frame}.png")))
        .unwrap();
    }
    let mut rasters = vec![
        json!({"id":"sel","channel":"selector","source":"selector.####.png",
        "component":"luma","first":1001,"last":last}),
    ];
    // Exactly 60%, 80% and 20% in 16-bit. The cut is deeper on the left.
    for (name, level) in [("paint", 39321), ("cap", 52428), ("cut", 13107)] {
        Plane::from_fn(W, H, |x, _| {
            Luma([if name == "cut" && x < 8 { 65535 } else { level }])
        })
        .save(dir.join(format!("{name}.png")))
        .unwrap();
        rasters.push(
            json!({"id":name,"channel":name,"source":format!("{name}.png"),
            "component":"luma","first":1001,"last":last}),
        );
    }
    let project = json!({"version":1,"revision":3,"width":W,"height":H,"fps":24,
        "first":1001,"last":last,"source":"plate.png","rasters":rasters});
    fs::write(dir.join("shot.roto"), project.to_string()).unwrap();
}

fn run(dir: &Path, args: &[&str]) -> Value {
    let output = Command::new(BIN)
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{args:?} {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn refine(dir: &Path, output: &str, recipe: Value) -> Value {
    run(
        dir,
        &[
            "refine",
            "shot.roto",
            "--base",
            "selector",
            "--revision",
            "3",
            "--output",
            output,
            "--json",
            &recipe.to_string(),
        ],
    )
}

fn read(dir: &Path, file: &str) -> Value {
    serde_json::from_slice(&fs::read(dir.join(file)).unwrap()).unwrap()
}

fn matte(dir: &Path, stage: &str, f: i32) -> Plane {
    let image = image::open(dir.join(format!("{stage}/matte.{f}.png"))).unwrap();
    image.as_luma16().expect("expected 16-bit coverage").clone()
}

#[test]
fn raw_keeps_fractional_levels_and_hard_cleanup_only_changes_membership() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    fixture(dir, 1001);
    let mut recipe = json!({"cleanup":{"black":0.1,"white":0.9,"gamma":2.0,
        "threshold":0.55,"remove_islands":1,"fill_holes":1},"passes":[{"mode":"raw"}]});
    let report = refine(dir, "soft", recipe.clone());
    assert_eq!(report, read(dir, "soft/report.json"));
    assert_eq!(report["revision"], 3);
    assert_eq!(report["passes"][0]["mode"], "raw");
    let selector = matte(dir, "soft/selector", 1001);
    assert_eq!(selector.get_pixel(EDGE, 5)[0], 19661);
    let raw = matte(dir, "soft/raw", 1001);
    assert!(raw.get_pixel(EDGE, 5)[0].abs_diff(32768) <= 1);
    assert_eq!(matte(dir, "soft/final", 1001), raw);
    let hard = matte(dir, "soft/hard", 1001);
    let prepared = matte(dir, "soft/prepared", 1001);
    for (x, y, v) in hard.enumerate_pixels() {
        let expected = if x > EDGE && (x, y) != (76, 0) {
            65535
        } else {
            0
        };
        assert_eq!(v[0], expected, "hard on ({x},{y})");
        assert_eq!(
            prepared.get_pixel(x, y)[0],
            if x == EDGE {
                raw.get_pixel(x, y)[0]
            } else {
                expected
            }
        );
    }
    recipe["passes"][0]["mode"] = json!("hard");
    refine(dir, "binary", recipe);
    assert_eq!(matte(dir, "binary/final", 1001), hard);
}

#[test]
fn guided_corrects_a_color_edge_and_baked_projects_reopen_after_moving() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    fixture(dir, 1003);
    let original = fs::read(dir.join("shot.roto")).unwrap();
    let selector = fs::read(dir.join("selector.1002.png")).unwrap();
    let recipe = json!({"passes":[{"mode":"guided","smooth":{"radius":2.0}}],
        "finish":{"offset":[0.5,0.0]}});
    fs::write(dir.join("edge.json"), recipe.to_string()).unwrap();
    let report = run(
        dir,
        &[
            "refine",
            "shot.roto",
            "--base",
            "selector",
            "--output",
            "bake",
            "--recipe",
            "edge.json",
            "--first",
            "1002",
            "--last",
            "1003",
        ],
    );
    assert_eq!(report["frames"], 2);
    assert_eq!(report["passes"][0]["mode"], "guided");
    assert_eq!(fs::read(dir.join("shot.roto")).unwrap(), original);
    assert_eq!(fs::read(dir.join("selector.1002.png")).unwrap(), selector);
    fs::rename(dir.join("bake"), dir.join("moved")).unwrap();
    let take = read(dir, "moved/refined.roto");
    assert_eq!(take["revision"], 0);
    assert_eq!(take["rasters"][0]["source"], "final/matte.####.png");
    assert_eq!(take["rasters"][0]["first"], 1002);
    assert_eq!(take["rasters"].as_array().unwrap().len(), 1);
    assert!(!dir.join("moved/final/matte.1001.png").exists());
    run(dir, &["inspect", "moved/tracked.roto"]);
    run(
        dir,
        &[
            "render",
            "moved/stages.roto",
            "--output",
            "stages",
            "--format",
            "png-splits",
            "--first",
            "1002",
        ],
    );
    run(
        dir,
        &[
            "render",
            "moved/refined.roto",
            "--output",
            "delivery",
            "--format",
            "png-splits",
            "--first",
            "1002",
        ],
    );
    for f in [1002, 1003] {
        assert_eq!(matte(dir, "moved/hard", f).get_pixel(EDGE, 20)[0], 0);
        let edge = matte(dir, "moved/pass01", f);
        assert!(edge.get_pixel(EDGE, 20)[0] > 32768);
        assert_eq!(matte(dir, "stages/pass01", f), edge);
        let finished = matte(dir, "moved/finished", f);
        let average = (u32::from(edge.get_pixel(EDGE, 20)[0])
            + u32::from(edge.get_pixel(EDGE - 1, 20)[0]))
            / 2;
        assert!(u32::from(finished.get_pixel(EDGE, 20)[0]).abs_diff(average) <= 1);
        assert_eq!(matte(dir, "delivery/alpha", f), finished);
        assert_eq!(matte(dir, "moved/final", f), finished);
    }
}

#[test]
fn ordered_composite_is_not_over_and_uses_finished_coverage() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    fixture(dir, 1001);
    let mut recipe = json!({"passes":[{"mode":"raw"}],"finish":{"gamma":3.0},"composite":[
        {"channel":"paint","op":"add"},{"channel":"cap","op":"intersect"},
        {"channel":"paint","op":"multiply"},{"channel":"cut","op":"subtract"},
        {"channel":"paint","op":"holdout"}]});
    refine(dir, "forward", recipe.clone());
    recipe["composite"].as_array_mut().unwrap().reverse();
    refine(dir, "reverse", recipe);
    let forward = matte(dir, "forward/final", 1001);
    let reverse = matte(dir, "reverse/final", 1001);
    assert_ne!(forward, reverse);
    assert_eq!(
        matte(dir, "forward/stable", 1001),
        matte(dir, "reverse/stable", 1001)
    );
    for (x, y, a) in matte(dir, "forward/selector", 1001).enumerate_pixels() {
        let finished = (f64::from(a[0]) / 65535.).cbrt();
        let cut = if x < 8 { 1. } else { 0.2 };
        let expected =
            ((finished.clamp(0.6, 0.8) * 0.6 - cut).max(0.) * 0.4 * 65535.).round() as u16;
        assert!(
            forward.get_pixel(x, y)[0].abs_diff(expected) <= 1,
            "({x},{y})"
        );
        assert_eq!(reverse.get_pixel(x, y)[0], 39321);
    }
}

#[test]
fn pulse_is_repaired_but_pins_absences_and_cuts_survive() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    fixture(dir, 1010);
    let report = refine(
        dir,
        "time",
        json!({"passes":[{"mode":"raw"}],
        "motion_aware":true,"stabilize":{"strength":1.0},"pins":[1004],"cuts":[1006],"absent":[[1008,1008]],
        "composite":[{"channel":"paint","op":"add"}]}),
    );
    let review = &report["review"];
    assert_eq!(review["skipped"]["pinned"], 1);
    assert_eq!(review["skipped"]["absent"], 1);
    assert_eq!(review["contour_changes"], 0);
    assert_eq!(review["motion"]["checked_windows"], 3);
    assert_eq!(review["first_segments"][0]["last"], 1005);
    assert_eq!(review["first_segments"][1]["first"], 1006);
    assert_eq!(matte(dir, "time/stable", 1002).get_pixel(EDGE, 2)[0], 19661);
    let delta = matte(dir, "time/correction", 1002);
    assert_eq!(delta.get_pixel(EDGE, 2)[0], 29491 - 19661);
    assert_eq!(delta.get_pixel(EDGE + 5, 2)[0], 0);
    for f in [1001, 1004, 1005, 1006, 1007, 1009, 1010] {
        assert_eq!(
            matte(dir, "time/stable", f),
            matte(dir, "time/finished", f),
            "frame {f}"
        );
    }
    for stage in ["selector", "hard", "stable", "final"] {
        assert!(
            matte(dir, &format!("time/{stage}"), 1008)
                .as_raw()
                .iter()
                .all(|&a| a == 0)
        );
    }
    assert_eq!(matte(dir, "time/final", 1009).get_pixel(0, 0)[0], 39321);
}

#[test]
fn failures_at_preflight_and_during_compositing_leave_no_partial_bakes() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    fixture(dir, 1003);
    let source = fs::read(dir.join("shot.roto")).unwrap();
    fs::create_dir(dir.join("existing")).unwrap();
    fs::write(dir.join("existing/keep"), "sentinel").unwrap();
    let reject = |out: &str, rev: &str, recipe: Value, reason: &str| {
        let p = Command::new(BIN)
            .current_dir(dir)
            .args([
                "refine",
                "shot.roto",
                "--base",
                "selector",
                "--output",
                out,
                "--revision",
                rev,
                "--json",
                &recipe.to_string(),
            ])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&p.stderr);
        assert!(
            !p.status.success() && stderr.contains(reason),
            "{recipe}: {stderr}"
        );
        assert!(!dir.join("reject").exists());
        assert!(!dir.read_dir().unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".refine-")
        }));
        assert_eq!(fs::read(dir.join("shot.roto")).unwrap(), source);
    };
    reject("existing", "3", json!({}), "new refinement directory");
    assert_eq!(
        fs::read_to_string(dir.join("existing/keep")).unwrap(),
        "sentinel"
    );
    reject("reject", "2", json!({}), "revision conflict");
    reject("reject", "3", json!({"finish":{"gamma":0}}), "gamma");
    reject(
        "reject",
        "3",
        json!({"passes":[{"mode":"raw"},{"mode":"hard"}]}),
        "first-pass",
    );
    reject(
        "reject",
        "3",
        json!({"pins":[1002],"absent":[[1002,1003]]}),
        "visible range",
    );
    // All selection, pass and first post-processing frames have been baked
    // before this missing artist mask is requested.
    fs::remove_file(dir.join("cap.png")).unwrap();
    reject(
        "reject",
        "3",
        json!({"composite":[{"channel":"cap","op":"add"}]}),
        "cap.png",
    );
}

#[test]
fn preview_trimap_respects_paint_limits_and_does_not_change_input() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fixture(dir, 1002);
    Plane::new(W, H)
        .save(dir.join("selector.1002.png"))
        .unwrap();
    let band = json!({"erode":0,"dilate":0,"overlay":1.0,"unknown":"paint","outside_only":true});
    let report = refine(
        dir,
        "inspect",
        json!({"passes":[{"mode":"trimap","band":band}]}),
    );
    assert_eq!(report["selection"]["first_empty"], json!([1002]));
    assert_eq!(report["passes"][0]["weak_guide_count"], 2);
    assert!(!dir.join("inspect/pass01_delta").exists());
    let guide = image::open(dir.join("inspect/pass01_trimap/matte.1001.png"))
        .unwrap()
        .to_luma8();
    let rgb = image::open(dir.join("inspect/pass01_overlay/matte.1001.png"))
        .unwrap()
        .to_rgb8();
    assert_eq!(guide.get_pixel(20, 25)[0], 128);
    assert_eq!(guide.get_pixel(65, 25)[0], 255);
    assert_eq!(rgb.get_pixel(20, 25).0, [255, 0, 255]);
    assert_eq!(rgb.get_pixel(65, 25).0, [0, 76, 0]);
    assert_eq!(rgb.get_pixel(49, 25).0, [255, 255, 255]);
    assert_eq!(
        matte(dir, "inspect/final", 1001),
        matte(dir, "inspect/selector", 1001)
    );
    let mixed = refine(
        dir,
        "mix",
        json!({"passes":[{"mode":"detail","channel":"cap","band":band}]}),
    );
    assert_eq!(mixed["passes"][0]["fallback_count"], 1);
    let alpha = matte(dir, "mix/final", 1001);
    assert_eq!(alpha.get_pixel(20, 25)[0], 52428);
    assert_eq!(alpha.get_pixel(65, 25)[0], 65535);
    assert!(matte(dir, "mix/final", 1002).pixels().all(|p| p[0] == 0));
}

#[test]
fn cleanup_can_fill_the_face_while_preserving_the_hair() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fixture(dir, 1001);
    // cut is full white only in the first eight columns. Remove the dot
    // inside that window while preserving an equally small hole elsewhere.
    refine(
        dir,
        "regional",
        json!({"passes":[{"mode":"hard"}],
        "cleanup":{"region":"cut","remove_islands":8,"fill_holes":8}}),
    );
    let hard = matte(dir, "regional/hard", 1001);
    assert_eq!(hard.get_pixel(4, 3)[0], 0);
    assert_eq!(hard.get_pixel(77, 8)[0], 0);
    assert_eq!(hard.get_pixel(78, 8)[0], 65535);
}
