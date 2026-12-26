//! End-to-end staged refinement with real CLI calls and synthetic plates.
use image::{GrayImage, Luma};
use serde_json::{Value, json};
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn refine(dir: &Path, project: &str, base: &str, out: &str, recipe: Value) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rotoisfun"));
    cmd.current_dir(dir);
    if dir.join("fixture.py").is_file() {
        cmd.args(["--register", "fixture=fixture.py"]);
    }
    cmd.args([
        "refine",
        project,
        "--base",
        base,
        "--output",
        out,
        "--json",
        &recipe.to_string(),
    ])
    .output()
    .unwrap()
}

fn success(out: Output) -> Value {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

fn plane(dir: &Path, stage: &str, f: u32) -> image::ImageBuffer<Luma<u16>, Vec<u16>> {
    image::open(dir.join(format!("{stage}/matte.{f}.png")))
        .unwrap()
        .as_luma16()
        .expect("16-bit matte")
        .clone()
}

#[cfg(unix)]
#[test]
fn registered_selector_and_model_receive_aligned_crops_per_visible_interval() {
    use image::{Rgb, RgbImage};
    use std::os::unix::fs::PermissionsExt;

    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("Skipping the executable helper fixture because python3 is unavailable");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    // A stdlib-only helper echoes the seed as the selector and the red
    // plate plane as model coverage. Capture what crossed the process
    // boundary so we can inspect it after the job removed scratch space.
    let helper = dir.join("fixture.py");
    fs::write(
        &helper,
        r#"#!/usr/bin/env python3
import json, pathlib, shutil, sys
req = json.load(sys.stdin)
p, opts = req['project'], req['options']
guide, = p['rasters']
assert not p['brief'] and not p['shapes'] and not guide['enabled']
role = guide['id']
assert role in ('seed', 'trimap')
assert opts == ({'mask':'seed','tag':1} if role == 'seed' else {'trimap':'trimap','tag':2})
with open('calls.jsonl', 'a') as log:
    print(json.dumps([role, p['first'], p['last'], p['width'], p['height']]), file=log)
dest = str(pathlib.Path(req['output']) / 'result.####.png')
for f in range(p['first'], p['last']+1):
    frame = lambda s: s.replace('####', str(f))
    rgb, mask = frame(p['source']), frame(guide['source'])
    shutil.copyfile(rgb, f'{role}.plate.{f}.png')
    shutil.copyfile(mask, f'{role}.guide.{f}.png')
    shutil.copyfile(mask if role == 'seed' else rgb, frame(dest))
print(json.dumps({'source':dest, 'component':'luma' if role == 'seed' else 'red'}))
"#,
    )
    .unwrap();
    fs::set_permissions(&helper, fs::Permissions::from_mode(0o700)).unwrap();

    // Two failed model responses, all black and all white, must fall
    // back to the first pass within the crop, including its padding.
    for f in 1001..=1007 {
        let red = match f {
            1003 => 0,
            1007 => 255,
            _ => 102,
        };
        RgbImage::from_fn(40, 24, |x, y| Rgb([red, x as u8, (y + f - 1000) as u8]))
            .save(dir.join(format!("plate.{f}.png")))
            .unwrap();
    }
    let seed = GrayImage::from_fn(40, 24, |x, _| {
        Luma([match x {
            0..=18 => 0,
            19 => 51,
            _ => 255,
        }])
    });
    seed.save(dir.join("hint.png")).unwrap();
    GrayImage::from_pixel(40, 24, Luma([204]))
        .save(dir.join("detail.png"))
        .unwrap();
    let rasters: Vec<_> = ["hint", "detail"]
        .into_iter()
        .map(|name| {
            json!({
                "id":name,"channel":name,"source":format!("{name}.png"),"component":"luma",
                "first":1001,"last":1007
            })
        })
        .collect();
    let source = json!({"version":1,"revision":7,"width":40,"height":24,"fps":24,
        "first":1001,"last":1007,"brief":"private", "source":"plate.####.png", "rasters":rasters})
    .to_string();
    fs::write(dir.join("shot.roto"), &source).unwrap();
    let recipe = json!({
        "cuts":[1003],"absent":[[1005,1005]],
        "selector":{"helper":"fixture","seed":"hint","crop":[5,4,30,17],"padding":3,"options":{"tag":1}},
        "passes":[
            {"mode":"raw"},
            {"mode":"model","inference":{"helper":"fixture","crop":[14,7,9,10],"padding":3,"options":{"tag":2}},
                "band":{"erode":1,"dilate":1}},
            {"mode":"detail","channel":"detail","band":{"erode":0,"dilate":0,"amount":0.5}}
        ]
    });
    let report = success(refine(dir, "shot.roto", "subject", "take", recipe));
    assert_eq!(report["passes"][1]["region"], json!([11, 4, 15, 16]));
    assert_eq!(report["passes"][1]["first_fallbacks"], json!([1003, 1007]));
    assert_eq!(report["passes"][1]["unknown_pixels"], 3 * 16 * 6);
    let calls = fs::read_to_string(dir.join("calls.jsonl")).unwrap();
    let rows: Vec<Value> = calls
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(
        rows,
        vec![
            json!(["seed", 1001, 1002, 36, 23]),
            json!(["seed", 1003, 1004, 36, 23]),
            json!(["seed", 1006, 1007, 36, 23]),
            json!(["trimap", 1001, 1002, 15, 16]),
            json!(["trimap", 1003, 1004, 15, 16]),
            json!(["trimap", 1006, 1007, 15, 16])
        ]
    );
    assert_eq!(fs::read_to_string(dir.join("shot.roto")).unwrap(), source);
    assert!(!dir.join("take").read_dir().unwrap().any(|e| {
        e.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with("inference-")
    }));
    for f in 1001..=1007 {
        let initial = plane(dir, "take/pass01", f);
        let model = plane(dir, "take/pass02", f);
        let diff = plane(dir, "take/pass02_delta", f);
        let final_matte = plane(dir, "take/final", f);
        if f == 1005 {
            for stage in [&initial, &model, &final_matte] {
                assert!(stage.as_raw().iter().all(|&a| a == 0));
            }
            continue;
        }
        let plate = image::open(dir.join(format!("plate.{f}.png"))).unwrap();
        let guide = image::open(dir.join(format!("take/pass02_trimap/matte.{f}.png"))).unwrap();
        assert_eq!(guide.color(), image::ColorType::L8);
        for (role, x, y, w, h) in [("seed", 2, 1, 36, 23), ("trimap", 11, 4, 15, 16)] {
            let read = |name| image::open(dir.join(format!("{role}.{name}.{f}.png"))).unwrap();
            assert_eq!(read("plate"), plate.crop_imm(x, y, w, h));
            if role == "seed" {
                assert_eq!(
                    read("guide").to_luma8(),
                    image::imageops::crop_imm(&seed, x, y, w, h).to_image()
                );
            } else {
                assert_eq!(read("guide"), guide.crop_imm(x, y, w, h));
            }
        }
        // Verify every pixel, including the halo and both crop boundaries.
        for (x, y, p) in initial.enumerate_pixels() {
            let seed_value = if (2..38).contains(&x) && y >= 1 {
                u16::from(seed.get_pixel(x, y)[0]) * 257
            } else {
                0
            };
            assert_eq!(p[0], seed_value);
            let inside = (11..26).contains(&x) && (4..20).contains(&y);
            if !inside {
                assert_eq!(diff.get_pixel(x, y)[0], 0);
            }
            let mixed = if inside && (18..=20).contains(&x) && !matches!(f, 1003 | 1007) {
                26214
            } else {
                seed_value
            };
            assert_eq!(model.get_pixel(x, y)[0], mixed, "model {f} at {x},{y}");
            // The final zero-radius guide must be rebuilt from the softened
            // model result. Pixels 18 and 20 were hard in the original seed.
            let expected = if mixed == 0 || mixed == 65535 {
                mixed
            } else {
                mixed / 2 + 26214
            };
            assert!(
                final_matte.get_pixel(x, y)[0].abs_diff(expected) <= 1,
                "detail {f} at {x},{y}"
            );
        }
    }

    // Reopen the cached selector and the intermediate model matte with no
    // registered helpers. Both bakes should reconstruct coverage exactly.
    fs::remove_file(helper).unwrap();
    for (project, channel, output, cached) in [
        (
            "take/tracked.roto",
            "subject",
            "from-selector",
            "take/selector",
        ),
        ("take/stages.roto", "pass02", "from-model", "take/pass02"),
    ] {
        success(refine(
            dir,
            project,
            channel,
            output,
            json!({"passes":[{"mode":"raw"}]}),
        ));
        for f in 1001..=1007 {
            assert_eq!(
                plane(dir, &format!("{output}/final"), f),
                plane(dir, cached, f)
            );
        }
    }
    assert_eq!(fs::read_to_string(dir.join("calls.jsonl")).unwrap(), calls);
}

#[test]
fn strict_spline_tracks_bake_in_memory_and_fail_closed_on_loss_or_discontinuity() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    for f in 1001..=1003 {
        GrayImage::from_fn(128, 96, |x, y| {
            let u = (x + 128 - (f - 1001) * 4) % 128;
            Luma([((u * 37 + y * 83 + u * y * 13 + u * u * 7) % 251) as u8])
        })
        .save(dir.join(format!("plate.{f}.png")))
        .unwrap();
    }
    let source = json!({"version":1,"revision":8,"width":128,"height":96,"fps":24,
        "first":1001,"last":1003,"source":"plate.####.png",
        "shapes":[{"id":"panel","channel":"subject","keys":{"1001":{"points":[
            {"p":[25,20]}, {"p":[95,20]}, {"p":[95,76]}, {"p":[25,76]}]}}}]
    })
    .to_string();
    fs::write(dir.join("shot.roto"), &source).unwrap();
    let recipe = json!({"tracks":[{"id":"panel","method":"translation","search":8,"from":1001,"to":1003}],
        "passes":[{"mode":"hard"}]});
    let run = |out, recipe| refine(dir, "shot.roto", "subject", out, recipe);
    let report = success(run("tracked", recipe.clone()));
    assert_eq!(report["tracking"][0]["written"], 2);
    let saved: Value =
        serde_json::from_slice(&fs::read(dir.join("tracked/tracked.roto")).unwrap()).unwrap();
    let x = saved["shapes"][0]["keys"]["1003"]["points"][0]["p"][0]
        .as_f64()
        .unwrap();
    assert!((x - 33.).abs() < 0.1);
    assert_eq!(
        plane(dir, "tracked/final", 1001).get_pixel(29, 48)[0],
        65535
    );
    assert_eq!(plane(dir, "tracked/final", 1003).get_pixel(29, 48)[0], 0);
    let reject = |recipe, reason: &str| {
        let result = run("reject", recipe);
        let error = String::from_utf8_lossy(&result.stderr);
        assert!(
            !result.status.success() && error.contains(reason),
            "{error}"
        );
        assert!(!dir.join("reject").exists());
        assert_eq!(fs::read_to_string(dir.join("shot.roto")).unwrap(), source);
    };
    let mut cut = recipe.clone();
    cut["cuts"] = json!([1003]);
    reject(cut, "cut");
    let mut absent = recipe.clone();
    absent["absent"] = json!([[1002, 1002]]);
    reject(absent, "cut");
    // The first step remains trackable. A second-step failure must discard
    // even the successful first key and publish no output directory.
    GrayImage::new(128, 96)
        .save(dir.join("plate.1003.png"))
        .unwrap();
    reject(recipe, "tracking failed");
}
