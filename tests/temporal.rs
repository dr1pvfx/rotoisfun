//! End-to-end QC against rendered vector animation and imported soft mattes.
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

fn qc(root: &Path, p: Value, args: &[&str]) -> Value {
    fs::write(root.join("test.roto"), p.to_string()).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_rotoisfun"))
        .current_dir(root)
        .args(["qc", "test.roto", "--channel", "car"])
        .args(args)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    serde_json::from_slice(&result.stdout).unwrap()
}

fn pan(positions: &[f64]) -> Value {
    let mut keys = json!({});
    for (i, &x) in positions.iter().enumerate() {
        let y = 4. + i as f64 * 0.25;
        keys[(1001 + i).to_string()] = json!({"points":[
            {"p":[x,y]},{"p":[x+20.,y]},{"p":[x+20.,y+15.]},{"p":[x,y+15.]}
        ]});
    }
    json!({"version":1,"revision":0,"width":100,"height":48,"fps":24,"first":1001,"last":1000+positions.len(),
        "shapes":[{"id":"car body","channel":"car","keys":keys}]})
}

#[test]
fn finds_one_bad_position_even_during_a_fast_pan() {
    let d = tempfile::tempdir().unwrap();
    let p = pan(&[5., 15., 25., 36., 45., 55., 65.]);
    let r = qc(d.path(), p.clone(), &[]);
    assert_eq!(r["temporal"]["checked_windows"], 5);
    assert_eq!(r["flag_count"], 1, "{r}");
    assert_eq!(r["first_flags"][0]["frame"], 1004);
    assert_eq!(r["first_flags"][0]["reason"], "position jitter");
    assert_eq!(r["first_flags"][0]["centroid_offset_px"], json!([1., 0.]));
    let r = qc(d.path(), p, &["--first", "1001", "--last", "1002"]);
    assert_eq!(r["temporal"]["checked_windows"], 0);
    assert_eq!(r["flag_count"], 0);
}

#[test]
fn a_fixed_marker_does_not_inherit_the_moving_mattes_pan() {
    let d = tempfile::tempdir().unwrap();
    let mut p = pan(&[5., 15., 25., 35., 45., 55., 65.]);
    p["shapes"].as_array_mut().unwrap().push(json!({
        "id":"marker","channel":"car","keys":{"1001":{"points":[
          {"p":[45,34]},{"p":[49,34]},{"p":[49,42]},{"p":[45,42]}
        ]}}
    }));
    let r = qc(d.path(), p, &[]);
    assert_eq!(r["flag_count"], 0, "{r}");
}

#[test]
fn stable_subpixel_moves_fades_and_soft_edges_pass() {
    let d = tempfile::tempdir().unwrap();
    let mut p = pan(&[3.25, 3.8, 4.35, 4.9, 5.45, 6., 6.55, 7.1, 7.65]);
    for (i, k) in p["shapes"][0]["keys"]
        .as_object_mut()
        .unwrap()
        .values_mut()
        .enumerate()
    {
        k["opacity"] = json!(0.55 + i as f64 * 0.05);
        k["feather"] = json!(1.5);
    }
    let r = qc(d.path(), p, &["--samples", "8"]);
    assert_eq!(r["flag_count"], 0, "{r}");
}

#[test]
fn detects_reversals_and_local_raster_chatter_without_an_area_change() {
    let d = tempfile::tempdir().unwrap();
    let r = qc(d.path(), pan(&[6., 7., 6.]), &[]);
    assert_eq!(r["first_flags"][0]["reason"], "position jitter");
    let p = json!({"version":1,"revision":1,"width":64,"height":64,"fps":24,"first":1,"last":3,
        "rasters":[{"id":"mask","channel":"car","source":"#.png","first":1,"last":3,"component":"luma"}]});
    for f in 1..=3 {
        image::GrayImage::from_fn(64, 64, |x, y| {
            let mut inside = (10..54).contains(&x) && (10..54).contains(&y);
            // Trade coverage at top and bottom for coverage at left and right.
            if f == 2
                && (x == 9 || x == 54 || y == 10 || y == 53)
                && ((26..38).contains(&x) || (26..38).contains(&y))
            {
                inside = !inside;
            }
            image::Luma([if inside { 255 } else { 0 }])
        })
        .save(d.path().join(format!("{f}.png")))
        .unwrap();
    }
    let r = qc(d.path(), p.clone(), &[]);
    assert_eq!(r["range_pixels"], json!([1936., 1936.]));
    assert_eq!(r["flag_count"], 1, "{r}");
    assert_eq!(r["first_flags"][0]["frame"], 2);
    assert_eq!(r["first_flags"][0]["reason"], "local alpha reversal");
    assert!(r["first_flags"][0]["tile_origin"].is_array());
    image::GrayImage::from_fn(64, 64, |x, y| {
        image::Luma([if (10..54).contains(&x) && (10..54).contains(&y) {
            245
        } else {
            0
        }])
    })
    .save(d.path().join("2.png"))
    .unwrap();
    let r = qc(d.path(), p, &[]);
    assert_eq!(r["first_flags"][0]["reason"], "coverage flicker", "{r}");
}

#[test]
fn dropout_and_flash_are_temporal_even_past_the_detail_cap() {
    let d = tempfile::tempdir().unwrap();
    let mut p = pan(&[5.; 3]);
    p["shapes"][0]["keys"]["1002"]["opacity"] = json!(0.);
    let r = qc(d.path(), p, &[]);
    assert_eq!(r["flag_count"], 1, "{r}");
    assert_eq!(r["temporal"]["flag_count"], 1);
    assert_eq!(
        r["temporal"]["first_flag"],
        json!({"frame":1002,"reason":"single-frame dropout"})
    );
    assert_eq!(r["first_flags"][0]["reason"], "empty, single-frame dropout");

    let mut p = pan(&[5.]);
    p["last"] = json!(1103);
    p["shapes"][0]["start"] = json!(1102);
    p["shapes"][0]["end"] = json!(1102);
    let r = qc(d.path(), p.clone(), &[]);
    assert_eq!(r["first_flags"].as_array().unwrap().len(), 100);
    assert_eq!(r["temporal"]["checked_windows"], 101);
    assert_eq!(r["temporal"]["flag_count"], 1);
    assert_eq!(
        r["temporal"]["first_flag"],
        json!({"frame":1102,"reason":"single-frame flash"})
    );
    p["shapes"][0]["end"] = json!(1103);
    let r = qc(d.path(), p, &["--first", "1101"]);
    assert_eq!(r["temporal"]["flag_count"], 0);
    assert!(r["temporal"]["first_flag"].is_null());
}

#[test]
fn guarded_render_checks_every_output_plane_and_publishes_atomically() {
    let d = tempfile::tempdir().unwrap();
    // An opaque background hides the single-frame wobble in the combined
    // matte. The car channel still needs review in a multichannel EXR.
    let mut p = pan(&[10., 11., 10.]);
    p["shapes"].as_array_mut().unwrap().push(json!({
        "id":"large backing","channel":"backing","keys":{"1001":{"points":[
          {"p":[0,0]},{"p":[80,0]},{"p":[80,40]},{"p":[0,40]}
        ]}}
    }));
    let file = d.path().join("test.roto");
    fs::write(&file, p.to_string()).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_rotoisfun"))
            .current_dir(d.path())
            .args(args)
            .output()
            .unwrap()
    };

    let render = [
        "render",
        "test.roto",
        "--check-temporal",
        "--format",
        "exr",
        "--output",
        "split",
    ];
    let rejected = run(&render);
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("car at frame 1002"));
    assert!(!d.path().join("split").exists());
    assert!(fs::read_dir(d.path()).unwrap().all(|e| {
        !e.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".roto-render-")
    }));
    let alpha = run(&[
        "render",
        "test.roto",
        "--check-temporal",
        "--output",
        "union",
    ]);
    assert!(alpha.status.success());
    let json: Value = serde_json::from_slice(&alpha.stdout).unwrap();
    assert_eq!(json["temporally_checked"], json!(["alpha"]));

    let edits = json!([{"op":"stabilize","id":"car body","first":1001,"last":1003,"strength":1,"max_shift":1}]);
    assert!(
        run(&[
            "apply",
            "test.roto",
            "--revision",
            "0",
            "--json",
            &edits.to_string()
        ])
        .status
        .success()
    );
    let corrected = run(&render);
    assert!(
        corrected.status.success(),
        "{}",
        String::from_utf8_lossy(&corrected.stderr)
    );
    let json: Value = serde_json::from_slice(&corrected.stdout).unwrap();
    assert_eq!(
        json["temporally_checked"],
        json!(["alpha", "car", "backing"])
    );
    assert_eq!(fs::read_dir(d.path().join("split")).unwrap().count(), 3);
}
