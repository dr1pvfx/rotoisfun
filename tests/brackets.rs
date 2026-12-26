//! Short synthetic regressions for artist anchors and two-way tracking.
use serde_json::{Value, json};
use std::{fs, process::Command};

fn rectangle(x: i32, y: i32, w: i32, h: i32) -> Value {
    json!({"points":[{"p":[x,y]},{"p":[x+w,y]},{"p":[x+w,y+h]},{"p":[x,y+h]}]})
}

fn primary(first: &Value, last: &Value) -> Value {
    json!({"id":"panel","keys":{"1":first,"3":last}})
}

fn plate(shift: Option<i32>, flat_margins: bool) -> image::GrayImage {
    image::GrayImage::from_fn(384, 256, |x, y| {
        let Some(dx) = shift else {
            return image::Luma([128]);
        };
        let x = x as i32 - dx;
        if flat_margins && (!(73..290).contains(&x) || !(65..185).contains(&y)) {
            return image::Luma([128]);
        }
        let (x, y) = (x as f64, y as f64);
        let value = 128.
            + 28. * (0.193 * x + 0.067 * y).sin()
            + 31. * (0.097 * x - 0.251 * y).cos()
            + 24. * (0.443 * x + 0.319 * y).sin()
            + 23. * (0.357 * x - 0.473 * y).cos()
            + 20. * (0.029 * x + 0.641 * y).sin();
        image::Luma([value.round() as u8])
    })
}

fn track(
    shapes: Value,
    shifts: &[Option<i32>],
    flat_margins: bool,
    args: &[&str],
) -> (Value, Value) {
    let dir = tempfile::tempdir().unwrap();
    for (i, &dx) in shifts.iter().enumerate() {
        plate(dx, flat_margins)
            .save(dir.path().join(format!("{}.png", i + 1)))
            .unwrap();
    }
    let input = json!({
        "version":1,"revision":0,"width":384,"height":256,"fps":24,"first":1,"last":shifts.len(),
        "source":"#.png","shapes":shapes
    });
    let path = dir.path().join("test.roto");
    fs::write(&path, input.to_string()).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_rotoisfun"))
        .current_dir(dir.path())
        .args([
            "track",
            "test.roto",
            "--id",
            "panel",
            "--revision",
            "0",
            "--from",
            "1",
            "--to",
            &shifts.len().to_string(),
            "--detail",
        ])
        .args(args)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    let saved: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    if report["withheld"] == true {
        assert_eq!(saved, input, "withheld solve modified the project");
    }
    (report, saved)
}

fn assert_middle_x(report: &Value, saved: &Value, x: f64) {
    assert_eq!(report["written"], 1, "{report}");
    let p = &saved["shapes"][0]["keys"]["2"]["points"][0]["p"];
    assert!(
        (p[0].as_f64().unwrap() - x).abs() < 0.1,
        "expected x={x}, got {p} with {report}"
    );
}

#[test]
fn unsupported_landmarks_follow_measured_plane_between_equal_anchors() {
    // All four vertices sit in flat pixels. The interior records a camera bump.
    let key = rectangle(24, 24, 320, 195);
    let (report, saved) = track(
        json!([primary(&key, &key)]),
        &[Some(0), Some(6), Some(0)],
        true,
        &[
            "--method",
            "flow",
            "--search",
            "12",
            "--bidirectional",
            "--max-disagreement",
            "0.1",
        ],
    );
    assert_eq!(report["scores"][0]["local"]["direct"], 0, "{report}");
    assert_middle_x(&report, &saved, 30.);
}

#[test]
fn final_manual_key_does_not_require_tracking_a_region_into_a_blank_frame() {
    let key = rectangle(24, 24, 320, 195);
    let (report, saved) = track(
        json!([primary(&key,&key), {"id":"region","keys":{"1":key}}]),
        &[Some(0), Some(1), None],
        true,
        &["--method", "auto", "--region", "region", "--strict"],
    );
    assert!(report["stopped"].is_null(), "{report}");
    assert_middle_x(&report, &saved, 25.);
    assert!(saved["shapes"][1]["keys"]["2"].is_null());
}

#[test]
fn blending_cannot_exceed_search_or_write_partial_keys() {
    let a = rectangle(50, 50, 120, 100);
    let b = rectangle(150, 50, 120, 100);
    let (report, _) = track(
        json!([primary(&a, &b)]),
        &[Some(0); 3],
        false,
        &["--method", "auto", "--search", "4", "--bidirectional"],
    );
    assert_eq!(report["written"], 0, "{report}");
    assert_eq!(report["withheld"], true);
    assert!(report["stopped"]["frame"].is_number());
}

#[test]
fn a_manually_corrected_follower_cannot_move_the_primary_spline() {
    let key = rectangle(70, 50, 100, 100);
    // More points on the follower than the primary. A shared residual median
    // would let the artist's correction overpower the stationary panel.
    let circle = |x: f64| {
        let points: Vec<_> = (0..12)
            .map(|i| {
                let t = i as f64 * std::f64::consts::TAU / 12.;
                json!({"p":[x+32.*t.cos(),128.+32.*t.sin()]})
            })
            .collect();
        json!({"points":points})
    };
    // Cover both the pinned frame and its unpinned neighbors.
    for last in [3_usize, 5] {
        let mid = last.div_ceil(2);
        let shapes = json!([
            {"id":"panel","keys":{"1":key, (last.to_string()):key}},
            {"id":"label","keys":{
                "1":circle(240.), (mid.to_string()):circle(246.), (last.to_string()):circle(240.)
            }}
        ]);
        let (report, saved) = track(
            shapes,
            &vec![Some(0); last],
            false,
            &[
                "--method",
                "flow",
                "--search",
                "12",
                "--bidirectional",
                "--also",
                "label",
            ],
        );
        assert_eq!(report["written"], 2 * last - 5, "{report}");
        for frame in 2..last {
            let p = &saved["shapes"][0]["keys"][frame.to_string()]["points"][0]["p"];
            assert!(
                (p[0].as_f64().unwrap() - 70.).abs() < 0.1,
                "frame {frame}: {p} with {report}"
            );
        }
    }
}
