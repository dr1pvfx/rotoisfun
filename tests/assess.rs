use image::{Rgb, RgbImage};
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

fn cli(root: &Path, args: &[&str], error: Option<&str>) -> Value {
    let out = Command::new(env!("CARGO_BIN_EXE_rotoisfun"))
        .current_dir(root)
        .args(args)
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    if let Some(reason) = error {
        assert!(
            !out.status.success() && stderr.contains(reason),
            "{args:?} {stderr}"
        );
        return Value::Null;
    }
    assert!(out.status.success(), "{args:?} {stderr}");
    serde_json::from_slice(&out.stdout).unwrap()
}

const SUBJECT: Rgb<u8> = Rgb([211, 59, 51]);

fn shot(root: &Path) {
    // The subject stays still. Only the backing changes at the page boundary.
    for frame in 1001..=1014 {
        RgbImage::from_fn(128, 72, |x, y| {
            if (42..82).contains(&x) && (20..44).contains(&y) {
                SUBJECT
            } else if frame <= 1012 {
                Rgb([14, 220, 22])
            } else {
                Rgb([20, 33, 224])
            }
        })
        .save(root.join(format!("plate.{frame}.png")))
        .unwrap();
    }
    cli(
        root,
        &[
            "init",
            "shot.roto",
            "--source",
            "plate.####.png",
            "--first",
            "1001",
        ],
        None,
    );
}

#[test]
fn cropped_assessment_preserves_context_and_history_across_pages() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    shot(root);
    let before = fs::read(root.join("shot.roto")).unwrap();
    let summary = cli(
        root,
        &[
            "assess",
            "shot.roto",
            "--output",
            "review",
            "--crop",
            "42",
            "20",
            "40",
            "24",
        ],
        None,
    );
    assert_eq!(summary["frames_scanned"], 14);
    assert_eq!(summary["pages"], 2);
    assert_eq!(summary["size"], json!([128, 72]));
    assert_eq!(summary["crop"], json!([42, 20, 40, 24]));
    assert_eq!(summary["backing_candidates"], json!({"green":12,"blue":2}));
    assert_eq!(summary["cut_count"], 1);
    assert_eq!(summary["first_cut_candidates"], json!([1013]));
    assert_eq!(summary["difficulty"], json!({"medium":13,"hard":1}));

    // Review must use the saved evidence, even if the original sequence is offline.
    fs::remove_file(root.join("plate.1013.png")).unwrap();
    for (page, first, last) in [(1, 1001, 1012), (2, 1013, 1014)] {
        let report = cli(
            root,
            &["assess-page", "review", "--page", &page.to_string()],
            None,
        );
        assert_eq!(report["page"], page);
        assert_eq!(report["pages"], 2);
        assert_eq!(
            report["next_page"],
            if page == 1 { json!(2) } else { Value::Null }
        );
        assert_eq!(report["crop"], summary["crop"]);
        let rows = report["frames"].as_array().unwrap();
        assert_eq!(rows.len(), (last - first + 1) as usize);
        for (row, frame) in rows.iter().zip(first..=last) {
            assert_eq!(row["frame"], frame);
            assert_eq!(
                row["signals"]["backing"],
                if page == 1 { "green" } else { "blue" }
            );
            assert_eq!(row["signals"]["change"], 0.0);
            assert_eq!(row["signals"]["cut_candidate"], frame == 1013);
            if frame == 1013 {
                assert_eq!(row["difficulty"], "hard");
                assert!(
                    row["reasons"]
                        .as_array()
                        .unwrap()
                        .contains(&json!("possible_cut_or_flash"))
                );
            }
        }
        let path = root.join(report["sheet"].as_str().unwrap());
        assert_eq!(path, root.join(format!("review/page-{page:06}.png")));
        let image = image::open(path).unwrap().to_rgb8();
        let subject_pixels = image.pixels().filter(|&&rgb| rgb == SUBJECT).count();
        assert!(subject_pixels > image.len() / 3 / 2);
    }
    assert_eq!(before, fs::read(root.join("shot.roto")).unwrap());
}

#[test]
fn incomplete_scan_rolls_back_and_existing_reviews_are_preserved() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    shot(root);
    let args = ["assess", "shot.roto", "--output", "review"];
    let last = root.join("plate.1014.png");
    let bytes = fs::read(&last).unwrap();
    fs::remove_file(&last).unwrap();
    cli(root, &args, Some("assessing frame 1014"));
    assert!(!root.join("review").exists());
    assert!(!fs::read_dir(root).unwrap().any(|entry| {
        entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".assess-")
    }));
    fs::write(last, bytes).unwrap();
    let summary = cli(root, &args, None);
    assert_eq!(summary["crop"], json!([0, 0, 128, 72]));
    let path = root.join("review/assessment.json");
    let index = fs::read(&path).unwrap();
    cli(root, &args, Some("new assessment directory"));
    assert_eq!(fs::read(path).unwrap(), index);
    for page in ["0", "3"] {
        cli(
            root,
            &["assess-page", "review", "--page", page],
            Some("page must be"),
        );
    }
    let path = root.join("review/page-000002.json");
    let mut page: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    page["frames"].as_array_mut().unwrap().reverse();
    fs::write(path, page.to_string()).unwrap();
    cli(
        root,
        &["assess-page", "review", "--page", "2"],
        Some("nonconsecutive"),
    );
}

#[test]
fn invalid_crops_and_blank_projects_cannot_publish_reviews() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    cli(root, &["init", "blank.roto"], None);
    cli(
        root,
        &["assess", "blank.roto", "--output", "review"],
        Some("linked plate"),
    );
    shot(root);
    for (x, w) in [("0", "0"), ("80", "49"), ("4294967295", "1")] {
        cli(
            root,
            &[
                "assess",
                "shot.roto",
                "--output",
                "review",
                "--crop",
                x,
                "0",
                w,
                "72",
            ],
            Some("crop outside plate"),
        );
    }
    assert!(!root.join("review").exists());
}

fn label(first: i32, last: i32, subject: &str, screen: &str) -> Value {
    json!({"first":first,"last":last,"subject":subject,"screen":screen,"difficulty":"hard",
       "note":"Visual observation","risks":["fine_gaps","blur"]})
}

#[test]
fn separate_subject_and_screen_decisions_survive_the_cut() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    shot(root);
    cli(root, &["assess", "shot.roto", "--output", "review"], None);
    let args = [
        "plan",
        "shot.roto",
        "--assessment",
        "review",
        "--labels",
        "labels.json",
    ];
    let labels = json!({"cuts":[1013],"targets":{
        "strands":[label(1001,1012,"hair","green"),label(1013,1014,"hair","blue")],
        "car":[label(1001,1006,"rigid","none"),label(1007,1012,"absent","none"),label(1013,1014,"glass","none")],
        "background":[label(1001,1012,"uncertain","uncertain"),label(1013,1014,"sky","none")]
    }});
    fs::write(root.join("labels.json"), labels.to_string()).unwrap();
    let expected = cli(root, &args, None);
    assert_eq!(expected["needs_review"], 1);
    let find = |plan: &Value, name: &str, f: i32| {
        plan["intervals"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["target"] == name && r["visual"]["first"] == f)
            .unwrap()
            .clone()
    };
    assert_eq!(
        find(&expected, "car", 1001)["tools"]["method"],
        "rigid_splines"
    );
    assert_eq!(find(&expected, "car", 1007)["tools"]["method"], "absent");
    assert_eq!(
        find(&expected, "car", 1013)["tools"]["method"],
        "transmission"
    );
    assert_eq!(
        find(&expected, "background", 1001)["tools"]["method"],
        "review"
    );
    let sky = find(&expected, "background", 1013);
    assert!(sky["tools"]["key"].is_null());
    assert_eq!(sky["tools"]["method"], "sky_selection");
    assert_eq!(sky["reset_at_cut"], true);
    for (first, color) in [(1001, "green"), (1013, "blue")] {
        let hair = find(&expected, "strands", first);
        assert_eq!(hair["tools"]["method"], "soft_detail");
        assert_eq!(
            hair["tools"]["key"],
            json!({"helper":"chroma","options":{"screen":color}})
        );
    }
    // Register the test executable to exercise routing without launching any model.
    let helper = format!("corridorkey2={}", env!("CARGO_BIN_EXE_rotoisfun"));
    let registered = cli(
        root,
        &[&args[..], &["--register", &helper, "--output", "plan.json"]].concat(),
        None,
    );
    for f in [1001, 1013] {
        assert_eq!(
            find(&registered, "strands", f)["tools"]["key"],
            json!({"helper":"corridorkey2","options":{}})
        );
    }
    assert!(find(&registered, "background", 1013)["tools"]["key"].is_null());
    assert_eq!(
        registered,
        serde_json::from_slice::<Value>(&fs::read(root.join("plan.json")).unwrap()).unwrap()
    );
}

#[test]
fn refuse_incomplete_ambiguous_or_stale_plans() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    shot(root);
    cli(root, &["assess", "shot.roto", "--output", "review"], None);
    let check = |labels: Value, err: Option<&str>| {
        fs::write(root.join("labels.json"), labels.to_string()).unwrap();
        cli(
            root,
            &[
                "plan",
                "shot.roto",
                "--assessment",
                "review",
                "--labels",
                "labels.json",
            ],
            err,
        )
    };
    let single = label(1001, 1014, "deforming", "none");
    check(
        json!({"targets":{"arm":[single]}}),
        Some("cuts or dismissed"),
    );
    check(
        json!({"cuts":[1013],"targets":{"arm":[single]}}),
        Some("spans a confirmed cut"),
    );
    check(
        json!({"dismissed":[1013],"targets":{"arm":[label(1001,1013,"rigid","none")]}}),
        Some("missing frames 1014"),
    );
    for f in [1005, 1007] {
        check(
            json!({"targets":{"arm":[label(1001,1005,"rigid","none"),label(f,1014,"rigid","none")]}}),
            Some("expected frame 1006"),
        );
    }
    check(
        json!({"targets":{"sky":[label(1001,1014,"sky","blue")]}}),
        Some("natural sky"),
    );
    let labels = json!({"dismissed":[1013],"targets":{"arm":[single]}});
    let result = check(labels.clone(), None);
    assert_eq!(result["intervals"][0]["tools"]["method"], "bracketed_flow");
    let mut blink = label(1001, 1013, "deforming", "none");
    blink["risks"] = json!(["blink", "perspective"]);
    let sliver = label(1014, 1014, "deforming", "none");
    let result = check(
        json!({"dismissed":[1013],"targets":{"eyes":[blink,sliver]}}),
        None,
    );
    for row in result["intervals"].as_array().unwrap() {
        assert_eq!(row["tools"]["method"], "manual_keys");
        assert!(!row["tools"]["actions"].to_string().contains("track planar"));
    }
    let mut shot: Value =
        serde_json::from_slice(&fs::read(root.join("shot.roto")).unwrap()).unwrap();
    shot["revision"] = json!(2);
    fs::write(root.join("shot.roto"), shot.to_string()).unwrap();
    check(labels, Some("revision"));
}
