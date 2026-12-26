//! A textured strip translates and bends. Its initially straight top edge
//! cannot follow the motion under a single similarity or projective map.
use image::{GrayImage, Luma};
use serde_json::{Value, json};
use std::{f64::consts::TAU, fs, path::Path, process::Command};

type Point = [f64; 2];

fn bend(x: f64, step: f64) -> f64 {
    step * (0.6 - 1.8 * ((x - 32.) * TAU / 176.).cos())
}

fn plate(step: f64) -> GrayImage {
    GrayImage::from_fn(240, 160, |u, v| {
        // Inverse-sample a continuous texture in the original coordinates.
        let x = f64::from(u) + 0.5 - 2. * step;
        let y = f64::from(v) + 0.5 - bend(x, step);
        let value = 128.
            + 38. * (0.34 * x + 0.19 * y).sin()
            + 34. * (0.14 * x - 0.41 * y).cos()
            + 26. * (0.07 * x + 0.23 * y).sin()
            + 24. * (0.53 * x - 0.22 * y).sin();
        Luma([value.round() as u8])
    })
}

fn error(observed: &Value, [x, y]: Point, step: f64) -> f64 {
    let [u, v]: Point = serde_json::from_value(observed.clone()).unwrap();
    (u - x - 2. * step).hypot(v - y - bend(x, step))
}

fn run(dir: &Path, args: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_rotoisfun"))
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

#[test]
fn local_flow_follows_bending_edges_more_closely_than_similarity() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    for step in 0..=3 {
        plate(f64::from(step))
            .save(dir.join(format!("cloth.{step}.png")))
            .unwrap();
    }
    let xs = (0..=8).map(|i| 32. + 22. * f64::from(i));
    let contour: Vec<Point> = xs
        .clone()
        .map(|x| [x, 42.])
        .chain(xs.rev().map(|x| [x, 118.]))
        .collect();
    let points: Vec<_> = contour.iter().map(|p| json!({"p":p})).collect();
    let project = json!({
        "version":1,"revision":0,"width":240,"height":160,"fps":24,"first":0,"last":3,
        "source":"cloth.#.png", "shapes":[{"id":"cloth","keys":{"0":{"points":points}}}]
    })
    .to_string();
    fs::write(dir.join("flow.roto"), &project).unwrap();
    fs::write(dir.join("similarity.roto"), &project).unwrap();

    let seeds = [contour[0], contour[4], contour[8]];
    let tracks = run(
        dir,
        &[
            "track-points",
            "flow.roto",
            "--from",
            "0",
            "--to",
            "3",
            "--points",
            &json!(seeds).to_string(),
        ],
    );
    assert_eq!(tracks["backend"], "lk");
    assert_eq!(tracks["first_lost"], json!([null, null, null]), "{tracks}");
    for step in 0..=3 {
        let sample = &tracks["samples"][step];
        assert_eq!(sample["frame"], step);
        for (i, start) in seeds.iter().enumerate() {
            assert!(
                error(&sample["points"][i], *start, step as f64) < 0.5,
                "{sample}"
            );
        }
    }
    assert_eq!(fs::read_to_string(dir.join("flow.roto")).unwrap(), project);

    let solve = |method: &str| {
        let path = format!("{method}.roto");
        let report = run(
            dir,
            &[
                "track",
                &path,
                "--id",
                "cloth",
                "--revision",
                "0",
                "--from",
                "0",
                "--to",
                "3",
                "--method",
                method,
            ],
        );
        assert_eq!(report["written"], 3, "{report}");
        assert_eq!(report["reached"], 3, "{report}");
        let saved: Value = serde_json::from_slice(&fs::read(dir.join(path)).unwrap()).unwrap();
        let end = &saved["shapes"][0]["keys"]["3"]["points"];
        assert_eq!(end.as_array().unwrap().len(), contour.len());
        if method == "flow" {
            // Endpoints and center started collinear. By frame 3 their
            // vertical displacement difference is 3 * (1.8 + 1.8) px.
            let y = |i: usize| end[i]["p"][1].as_f64().unwrap();
            let arch = y(4) - 0.5 * (y(0) + y(8));
            assert!((arch - 10.8).abs() < 1., "top edge bent {arch:.3} px");
        }
        let errors = contour
            .iter()
            .enumerate()
            .map(|(i, &p)| error(&end[i]["p"], p, 3.));
        (errors.map(|e| e * e).sum::<f64>() / contour.len() as f64).sqrt()
    };
    let rigid = solve("similarity");
    let flow = solve("flow");
    assert!(
        flow < 0.8 && flow < rigid * 0.25,
        "final anchor RMS in pixels, flow {flow:.3}, similarity {rigid:.3}"
    );
}
