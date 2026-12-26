use image::{Rgb, RgbImage};
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

fn cli(dir: &Path, args: &[&str], error: Option<&str>) -> Value {
    let res = Command::new(env!("CARGO_BIN_EXE_rotoisfun"))
        .current_dir(dir)
        .args(["--threads", "2"])
        .args(args)
        .output()
        .unwrap();
    let msg = String::from_utf8_lossy(&res.stderr);
    if let Some(reason) = error {
        assert!(
            !res.status.success() && msg.contains(reason),
            "{args:?} {msg}"
        );
        return Value::Null;
    }
    assert!(res.status.success(), "{args:?} {msg}");
    serde_json::from_slice(&res.stdout).unwrap()
}

fn fixture(dir: &Path) {
    for f in 1001..=1010 {
        let plate = RgbImage::from_fn(80, 48, |x, y| {
            if (23..58).contains(&x) && (9..40).contains(&y) {
                Rgb([255u8, (x % 10) as u8, 4])
            } else {
                Rgb([0, 230 + (x % 12) as u8, 2])
            }
        });
        plate.save(dir.join(format!("p.{f}.png"))).unwrap();
    }
    cli(
        dir,
        &[
            "init",
            "shot.roto",
            "--source",
            "p.####.png",
            "--first",
            "1001",
        ],
        None,
    );
    cli(dir, &["assess", "shot.roto", "--output", "scan"], None);
    let span = |a, b, k, s| json!({"first":a,"last":b,"subject":k,"screen":s,"difficulty":"hard","note":"visible boundary"});
    let labels = json!({"cuts":[1008],"targets":{
        "person":[span(1001,1003,"hair","none"),span(1004,1004,"absent","none"),span(1005,1007,"hair","none"),span(1008,1010,"hair","none")],
        "key":[span(1001,1007,"rigid","green"),span(1008,1010,"deforming","green")],
        "mixed":[span(1001,1007,"sky","none"),span(1008,1010,"rigid","none")],
        "review":[span(1001,1007,"uncertain","none"),span(1008,1010,"glass","none")]
    }});
    fs::write(dir.join("labels.json"), labels.to_string()).unwrap();
    cli(
        dir,
        &[
            "plan",
            "shot.roto",
            "--assessment",
            "scan",
            "--labels",
            "labels.json",
            "--output",
            "plan.json",
        ],
        None,
    );
}

fn solve(dir: &Path, name: &str, target: &str, settings: Value, err: Option<&str>) -> Value {
    cli(
        dir,
        &[
            "solve",
            "shot.roto",
            "--plan",
            "plan.json",
            "--revision",
            "0",
            "--target",
            target,
            "--output",
            name,
            "--json",
            &settings.to_string(),
        ],
        err,
    )
}

#[test]
fn routes_screen_rejects_bad_plans_and_verifies_png16() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fixture(dir);
    let source = fs::read(dir.join("shot.roto")).unwrap();
    for (target, settings, msg) in [
        ("other", json!({}), "missing in plan"),
        ("mixed", json!({}), "method changes"),
        ("review", json!({}), "resolve visual"),
        ("key", json!({"portrait":true}), "portrait needs"),
        (
            "key",
            json!({"selector":{"helper":"chroma","options":{"screen":"blue"}}}),
            "disagrees",
        ),
        ("key", json!({"tiles":[[1000,1,1]]}), "tile origins"),
        ("key", json!({"bad_option":true}), "unknown field"),
    ] {
        solve(dir, "rejected", target, settings, Some(msg));
        assert!(!dir.join("rejected").exists());
    }
    let solved = solve(dir, "work", "key", json!({}), None);
    assert_eq!(solved["selector"], "chroma");
    assert_eq!(solved["passes"][0]["mode"], "raw");
    assert_eq!(solved["solve"]["profile"], "green");
    assert_eq!(solved["solve"]["evidence"]["checked_windows"], 6);
    assert_eq!(solved["solve"]["evidence"]["changed"], 0);
    assert!(solved["stabilize"].is_null());
    let saved = cli(
        dir,
        &[
            "render",
            "work/delivery.roto",
            "--output",
            "rgba",
            "--check-temporal",
            "--verify",
        ],
        None,
    );
    assert_eq!(saved["verified_files"], 10);
    let img = image::open(dir.join("rgba/matte.1001.png"))
        .unwrap()
        .into_rgba16();
    assert_eq!(img.get_pixel(30, 20)[3], 65535);
    assert_eq!(img.get_pixel(0, 0)[3], 0);
    let split = cli(
        dir,
        &[
            "render",
            "work/delivery.roto",
            "--format",
            "png-splits",
            "--output",
            "split",
            "--verify",
            "--review-reason",
            "key reviewed",
        ],
        None,
    );
    assert_eq!(split["verified_files"], 20);
    assert!(dir.join("split/review.json").is_file());
    assert_eq!(fs::read(dir.join("shot.roto")).unwrap(), source);
    solve(
        dir,
        "work",
        "key",
        json!({}),
        Some("new refinement directory"),
    );
    let mut plan: Value =
        serde_json::from_slice(&fs::read(dir.join("plan.json")).unwrap()).unwrap();
    plan["assessment_id"] = json!("stale");
    fs::write(dir.join("plan.json"), plan.to_string()).unwrap();
    solve(dir, "stale", "key", json!({}), Some("plan and assessment"));
}

#[test]
#[cfg(unix)]
fn independent_estimate_resets_and_retunes_offline() {
    use std::os::unix::fs::PermissionsExt;
    if Command::new("python3").arg("-V").output().is_err() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fixture(dir);
    let helper = dir.join("model.py");
    fs::write(
        &helper,
        r#####"#!/usr/bin/env python3
import sys,json,pathlib,shutil
q=json.load(sys.stdin)
p=q["project"]
role="trimap" if p["rasters"] else q["options"].get("role","detail")
if role=="trimap":
    assert q["options"]=={"trimap":"trimap"}
    assert p["rasters"][0]["id"]=="trimap"
else:
    assert not p["rasters"] and "trimap" not in q["options"]
assert not p["brief"] and not p["shapes"]
with open("calls","a") as out:
    print(role,p["first"],p["last"],file=out)
dst=pathlib.Path(q["output"])
for f in range(p["first"],p["last"]+1):
    shutil.copyfile(p["source"].replace("####",str(f)),dst/f"test.{f}.png")
print(json.dumps({"source":str(dst/"test.####.png"),"component":"red"}))
"#####,
    )
    .unwrap();
    fs::set_permissions(&helper, fs::Permissions::from_mode(0o700)).unwrap();
    let config = json!({"portrait":true,"selector":{"helper":"sam2","options":{"role":"select"}},
        "pins":[1002],"tiles":[[1002,12,10],[1004,4,0],[1008,0,0]]});
    let run = |out: &str, opts: Value, more: &[&str]| {
        cli(
            dir,
            &[
                &[
                    "--register",
                    "sam2=model.py",
                    "--register",
                    "vitmatte=model.py",
                    "--register",
                    "rvm=model.py",
                    "solve",
                    "shot.roto",
                    "--target",
                    "person",
                    "--revision",
                    "0",
                    "--output",
                    out,
                    "--plan",
                    "plan.json",
                    "--json",
                    &opts.to_string(),
                ][..],
                more,
            ]
            .concat(),
            None,
        )
    };
    let dry = run("preflight", config.clone(), &["--dry-run"]);
    assert_eq!(dry["passes"][1]["mode"], "estimate");
    assert_eq!(dry["passes"][1]["helper"], "rvm");
    assert!(!dir.join("calls").exists() && !dir.join("preflight").exists());
    let mut guide = config.clone();
    guide["guide_only"] = json!(true);
    let pre = run("preflight", guide, &[]);
    assert_eq!(pre["passes"][0]["mode"], "trimap");
    assert!(dir.join("preflight/pass01_overlay.roto").is_file());
    assert!(pre["solve"]["candidate"].is_null());
    let result = run("take", config, &[]);
    assert_eq!(result["solve"]["motion"]["checked_windows"], 3);
    assert_eq!(result["solve"]["evidence"]["nonzero_absent_pixels"], 0);
    assert_eq!(result["solve"]["evidence"]["half_contour_changes"], 0);
    assert_eq!(result["solve"]["evidence"]["endpoint_changes"], 0);
    assert_eq!(result["solve"]["evidence"]["checked_windows"], 3);
    let calls = fs::read_to_string(dir.join("calls")).unwrap();
    let expected = ["select", "select", "trimap", "detail"]
        .into_iter()
        .flat_map(|role| {
            [(1001, 1003), (1005, 1007), (1008, 1010)]
                .into_iter()
                .map(move |(a, b)| format!("{role} {a} {b}\n"))
        })
        .collect::<String>();
    assert_eq!(calls, expected);
    fs::remove_file(helper).unwrap();
    let mix = &result["solve"]["reblend"];
    let result2 = cli(
        dir,
        &[
            "solve",
            "take/mix.roto",
            "--plan",
            "plan.json",
            "--revision",
            "0",
            "--target",
            "person",
            "--base",
            mix["base"].as_str().unwrap(),
            "--output",
            "rebaked",
            "--json",
            &mix["settings"].to_string(),
        ],
        None,
    );
    assert_eq!(result2["passes"][0]["mode"], "raw");
    for f in 1001..=1010 {
        let img = |name: &str| {
            image::open(dir.join(format!("{name}/final/matte.{f}.png")))
                .unwrap()
                .to_luma16()
        };
        assert_eq!(img("take"), img("rebaked"));
    }
    assert_eq!(fs::read_to_string(dir.join("calls")).unwrap(), expected);
}

#[test]
fn anchors_and_specialized_materials_on_an_independent_still() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    RgbImage::from_fn(80, 48, |x, _| {
        if x < 40 {
            Rgb([5u8, 14, 76])
        } else {
            Rgb([247, 80, 40])
        }
    })
    .save(dir.join("frame.png"))
    .unwrap();
    cli(dir, &["init", "shot.roto", "--source", "frame.png"], None);
    cli(dir, &["assess", "shot.roto", "--output", "scan"], None);
    let mut labels = json!({"targets":{}});
    let kinds = [
        "fine",
        "fur",
        "emission",
        "atmosphere",
        "shadow",
        "reflection",
    ];
    for kind in kinds {
        labels["targets"][kind] = json!([{"first":1,"last":1,"subject":kind,"screen":"none","difficulty":"hard","note":"Inspect the edge"}]);
    }
    fs::write(dir.join("labels.json"), labels.to_string()).unwrap();
    let plan = cli(
        dir,
        &[
            "plan",
            "shot.roto",
            "--assessment",
            "scan",
            "--labels",
            "labels.json",
            "--output",
            "plan.json",
        ],
        None,
    );
    assert_eq!(plan["targets"], kinds.len());
    let selector = json!({"helper":"sample_key","options":{"sample":{"frame":1,"background":[10,10],"foreground":[60,10],"radius":2}}});
    for kind in kinds {
        let r = solve(dir, kind, kind, json!({"selector":selector}), None);
        assert_eq!(r["solve"]["profile"], kind);
        assert_eq!(r["solve"]["temporal_range"], false);
        assert!(
            !r["solve"]["warnings"]
                .to_string()
                .contains("no_matched_samples")
        );
        assert_eq!(
            r["passes"][0]["mode"],
            if matches!(kind, "fine" | "fur") {
                "native"
            } else {
                "raw"
            }
        );
    }
    let anchors = json!([{"frame":1,"x":20,"y":12,"radius":3,"min":0.0,"max":0.1},
        {"frame":1,"x":54,"y":12,"min":0.9,"max":1.0},{"frame":1,"x":0,"y":0,"min":0.8,"max":1.0}]);
    let r = solve(
        dir,
        "verify",
        "emission",
        json!({"selector":selector,"anchors":anchors}),
        None,
    );
    assert_eq!(r["solve"]["anchors"]["checked"], 3);
    assert_eq!(r["solve"]["anchors"]["failed"], 1);
    assert_eq!(r["solve"]["warnings"], json!(["anchor_mismatch"]));
    fs::write(dir.join("anchors.json"), anchors.to_string()).unwrap();
    let check = cli(
        dir,
        &[
            "matte-check",
            "verify/delivery.roto",
            "--anchors",
            "anchors.json",
            "--all",
            "--compact",
        ],
        None,
    );
    assert_eq!(check["anchors"], r["solve"]["anchors"]);
    for bad in [
        json!({"frame":2,"x":4,"y":4,"min":0,"max":1}),
        json!({"frame":1,"x":0,"y":1,"radius":2,"min":0,"max":1}),
        json!({"frame":1,"x":0,"y":1,"min":1,"max":0}),
    ] {
        solve(
            dir,
            "rejected",
            "emission",
            json!({"selector":selector,"anchors":[bad]}),
            Some("anchor 0"),
        );
        assert!(!dir.join("rejected").exists());
    }
}

#[test]
fn ocio_validates_sequences_before_starting_the_python_runtime() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    for (args, message) in [
        (vec!["inspect", "--config", "untrusted.ocio"], "built-in"),
        (vec!["inspect", "--config", "show"], "startup"),
        (
            vec![
                "prepare",
                "--source",
                "p.####.exr",
                "--output",
                "proxy",
                "--input-space",
                "ACEScg",
            ],
            "set last",
        ),
        (
            vec![
                "prepare",
                "--source",
                "p.####.exr",
                "--last",
                "1003",
                "--output",
                "proxy",
                "--input-space",
                "ACEScg",
            ],
            "missing plate frame 1001",
        ),
        (
            vec![
                "prepare",
                "--source",
                "p.exr",
                "--last",
                "1003",
                "--output",
                "proxy",
                "--input-space",
                "ACEScg",
            ],
            "multiple frames",
        ),
    ] {
        let mut cmd = vec!["--ocio-python", "missing-python", "ocio"];
        cmd.extend(args);
        cli(dir, &cmd, Some(message));
        assert!(!dir.join("proxy").exists());
    }
}
