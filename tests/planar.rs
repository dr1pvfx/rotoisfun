//! CLI regression against a known, continuously sampled perspective warp.
use serde_json::{Value, json};
use std::{fs, process::Command};

type Point = [f64; 2];
type Matrix = [[f64; 3]; 3];
const STEP: Matrix = [
    [1.018, -0.009, 3.8],
    [0.012, 0.995, 1.8],
    [0.00009, -0.00007, 1.],
];

fn warp(m: Matrix, [x, y]: Point) -> Point {
    let [u, v, w] = m.map(|[a, b, c]| a * x + b * y + c);
    [u / w, v / w]
}

// Solve the two image equations for the preceding frame's coordinates.
fn unwarp([u, v]: Point) -> Point {
    let [[a, b, c], [d, e, f], [g, h, _]] = STEP;
    let (a, b, d, e) = (a - u * g, b - u * h, d - v * g, e - v * h);
    let det = a * e - b * d;
    let (x, y) = (u - c, v - f);
    [(e * x - b * y) / det, (a * y - d * x) / det]
}

fn plate(step: usize) -> image::GrayImage {
    image::GrayImage::from_fn(384, 256, |x, y| {
        let mut p = [x as f64 + 0.5, y as f64 + 0.5];
        for _ in 0..step {
            p = unwarp(p);
        }
        // Vary the directions and frequencies to avoid short repeating tiles.
        // Every frame samples the original surface, with no resampling drift.
        let [x, y] = p;
        let luma = 128.
            + 26. * (0.193 * x + 0.067 * y).sin()
            + 31. * (0.097 * x - 0.251 * y).cos()
            + 24. * (0.443 * x + 0.319 * y).sin()
            + 23. * (0.357 * x - 0.473 * y).cos()
            + 20. * (0.029 * x + 0.641 * y).sin();
        image::Luma([luma.round() as u8])
    })
}

fn rectangle(x: f64, y: f64, w: f64, h: f64) -> Value {
    json!({"opacity":0.75, "feather":1.5, "hold":false, "points":[
        {"p":[x,y], "i":[0.,32.], "o":[40.,0.]},
        {"p":[x+w,y], "i":[-40.,0.], "o":[0.,32.]},
        {"p":[x+w,y+h], "i":[0.,-32.], "o":[-40.,0.]},
        {"p":[x,y+h], "i":[40.,0.], "o":[0.,-32.]}
    ]})
}

fn xy(p: &Value) -> Point {
    [p[0].as_f64().unwrap(), p[1].as_f64().unwrap()]
}

fn near(a: Point, b: Point, tolerance: f64) {
    assert!(
        (a[0] - b[0]).hypot(a[1] - b[1]) < tolerance,
        "{a:?} vs {b:?} (limit {tolerance})"
    );
}

#[test]
fn planar_track_maps_curves_and_follows_manual_corrections() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    for step in 0..4 {
        plate(step)
            .save(dir.join(format!("plate.{}.png", 1001 + step)))
            .unwrap();
    }
    let input = json!({
        "version":1,"revision":0,"width":384,"height":256,"fps":24,"first":1001,"last":1004,
        "source":"plate.%04d.png",
        "shapes":[
            {"id":"panel", "keys":{"1001":rectangle(40., 32., 296., 188.)}},
            {"id":"label", "keys":{"1001":rectangle(92., 70., 120., 80.),
                                   "1003":rectangle(157., 94., 110., 78.)}}
        ]
    });
    let path = dir.join("shot.roto");
    fs::write(&path, input.to_string()).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_rotoisfun"))
        .current_dir(dir)
        .args([
            "track",
            "shot.roto",
            "--revision",
            "0",
            "--id",
            "panel",
            "--also",
            "label",
            "--from",
            "1001",
            "--to",
            "1004",
            "--method",
            "planar",
            "--search",
            "16",
            "--detail",
        ])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert!(report["stopped"].is_null(), "{report}");
    assert_eq!(report["written"], 5, "{report}");
    let scores = report["scores"].as_array().unwrap();
    assert_eq!(scores.len(), 3, "{report}");
    let saved: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    assert_eq!(saved["revision"], 1);

    for (step, score) in scores.iter().enumerate() {
        assert_eq!(score["frame"], 1002 + step);
        assert_eq!(score["model"], "planar");
        let m: Matrix = serde_json::from_value(score["matrix"].clone()).unwrap();
        assert!(score["rms"].as_f64().unwrap() < 0.1, "{score}");
        for p in [
            [40., 32.],
            [336., 32.],
            [40., 220.],
            [336., 220.],
            [192., 128.],
        ] {
            near(warp(m, p), warp(STEP, p), 0.1);
        }
        let frame = (1002 + step).to_string();
        for index in 0..2 {
            let keys = &saved["shapes"][index]["keys"];
            let anchors = &input["shapes"][index]["keys"];
            assert_eq!(keys["1001"], anchors["1001"]);
            let current = &keys[&frame];
            if !anchors[&frame].is_null() {
                assert_eq!(current, &anchors[&frame], "overwrote a manual key");
                continue;
            }
            let previous = &keys[(1001 + step).to_string()];
            assert_eq!(current["opacity"], previous["opacity"]);
            assert_eq!(current["feather"], previous["feather"]);
            assert_eq!(current["points"].as_array().unwrap().len(), 4);
            for j in 0..4 {
                let a = &previous["points"][j];
                let b = &current["points"][j];
                let p = xy(&a["p"]);
                near(xy(&b["p"]), warp(m, p), 0.001);
                for handle in ["i", "o"] {
                    // Independent directional derivative, evaluated at this
                    // vertex. Perspective also changes the length of a handle.
                    let [dx, dy] = xy(&a[handle]);
                    let at = |t: f64| warp(m, [p[0] + t * dx, p[1] + t * dy]);
                    let (lo, hi) = (at(-0.001), at(0.001));
                    let tangent = [(hi[0] - lo[0]) * 500., (hi[1] - lo[1]) * 500.];
                    near(xy(&b[handle]), tangent, 0.001);
                }
            }
        }
    }
}
