use super::*;
use clap::Parser;
use image::{GrayImage, Luma, Rgb};

fn moving(frame: i32) -> Frame {
    let edge = 36 + 2 * frame;
    let plate = RgbImage::from_fn(72, 72, |x, y| {
        let x = (x as i32 - edge) as f32;
        let y = y as f32;
        let v = 125.
            + 44. * (x * 0.41 + y * 0.17).sin()
            + 26. * (y * 0.36 - x * 0.15).cos()
            + 29. * (x * 0.025 * y).sin() * ((x - y) * 0.07).cos();
        Rgb([v as u8; 3])
    });
    let planes = (0..72 * 72)
        .map(|i| {
            let d = i % 72 - edge;
            let coverage = ((d + 4) as f32 / 8.).clamp(0., 1.);
            let after = (coverage * 65535.).round() as u16;
            let before = if frame == 0 && (-2..=1).contains(&d) && (32..40).contains(&(i / 72)) {
                65535
            } else {
                after
            };
            [before, after]
        })
        .collect();
    Frame::new(frame, plate, planes)
}

#[test]
fn patch_alignment_distinguishes_motion_from_a_pulse() -> Result<()> {
    let [a, b, c, d, e] = [-2, -1, 0, 1, 2].map(moving);
    let s = measure::window(&b, &c, &d, 6)?;
    assert!(s.high[0] > 16 && s.high[1] == 0, "{}", s.report(72 * 72));
    let f = measure::tile(&c, &[&b, &d, &a, &e], [0, 28, 28], 6)?;
    let t = &f["tile"];
    assert_eq!(t["crop"], json!([28, 28, 16, 16]));
    assert!(t["four_neighbor_pixels"].as_u64().unwrap() > 128, "{f}");
    assert!(t["four_neighbor_outliers"]["before"].as_u64().unwrap() > 16);
    assert_eq!(t["four_neighbor_outliers"]["after"], 0);
    for nb in t["neighbors"].as_array().unwrap() {
        assert!(nb["after"]["fixed_mae"].as_f64().unwrap() > 0.1);
        assert!(nb["after"]["aligned_mae"].as_f64().unwrap() < 0.01);
    }
    Ok(())
}

#[test]
fn unsupported_flat_image_is_not_a_zero_error_match() -> Result<()> {
    let mut f = moving(0);
    f.plate.fill(115);
    let s = measure::window(&f, &f, &f, 4)?.report(72 * 72);
    assert_eq!(s["coverage"], 0.);
    assert!(s["before_mae"].is_null() && s["after_mae"].is_null());
    Ok(())
}

fn project(dir: &std::path::Path) -> Result<Value> {
    let name = dir.join("sample.roto");
    for (file, alpha) in [("plate.png", 115), ("full.png", 255), ("empty.png", 0)] {
        GrayImage::from_pixel(12, 12, Luma([alpha])).save(dir.join(file))?;
    }
    let p = json!({"version":1,"revision":0,"first":1,"last":11,"width":12,"height":12,"fps":24.,
    "source":"plate.png","rasters":[
        {"id":"a","channel":"old","first":1,"last":11,"source":"empty.png","component":"luma"},
        {"id":"b","channel":"new","first":1,"last":11,"source":"full.png","component":"luma"}
    ]});
    std::fs::write(&name, p.to_string())?;
    Ok(json!({"project":name,"compare":"old","channel":"new"}))
}

fn run(v: Value) -> Result<Value> {
    serde_json::from_value::<Evidence>(v)?.run()
}

#[test]
fn endpoints_absences_and_cuts_are_excluded_from_alignment_only() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut job = project(dir.path())?;
    job["absent"] = json!([[7, 8]]);
    job["cuts"] = json!([5]);
    job["tiles"] = json!([[2, 1, 1], [4, 2, 2], [8, 1, 3], [10, 11, 11]]);
    let r = run(job)?;
    let s = &r["summary"];
    assert_eq!(s["checked_windows"], 3);
    assert_eq!(s["unmatched_windows"], 3);
    assert_eq!(s["half_contour_changes"], 11 * 144);
    assert_eq!(s["endpoint_changes"], 6 * 144);
    assert_eq!(s["nonzero_absent_pixels"], 2 * 144);
    assert_eq!(
        r["tiles"][0]["tile"]["neighbors"].as_array().unwrap().len(),
        3
    );
    assert_eq!(r["tiles"][1]["skipped"], "segment_endpoint");
    assert_eq!(r["tiles"][2]["skipped"], "absent");
    assert_eq!(r["tiles"][3]["tile"]["crop"], json!([11, 11, 1, 1]));
    Ok(())
}

#[test]
fn short_shots_and_input_validation() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let mut job = project(dir.path())?;
    for n in 1..=2 {
        job["last"] = json!(n);
        let s = run(job.clone())?;
        assert_eq!(s["summary"]["changed"], n * 144);
        assert!(s["summary"]["coverage"].is_null());
    }
    for (key, value) in [
        ("tiles", json!([[1, 12, 0]])),
        ("absent", json!([[1, 2], [2, 2]])),
        ("search", json!(0)),
        ("cuts", json!([3])),
        ("channel", json!("nonexistent")),
    ] {
        let mut bad = job.clone();
        bad[key] = value;
        assert!(run(bad).is_err());
    }
    let other = tempfile::tempdir()?;
    job["reference"] = project(other.path())?["project"].clone();
    assert!(run(job).unwrap_err().to_string().contains("same plate"));
    Ok(())
}

#[test]
fn cli_accepts_repeated_coordinates() {
    #[derive(Parser)]
    struct Request {
        #[command(flatten)]
        evidence: Evidence,
    }
    let req = Request::try_parse_from([
        "evidence",
        "p.roto",
        "--compare",
        "old",
        "--channel",
        "new",
        "--tiles",
        "5,10,1",
        "--tiles",
        "7,9,2",
        "--cuts",
        "3,10",
        "--absent",
        "1,2",
    ])
    .unwrap()
    .evidence;
    assert_eq!(req.tiles, [[5, 10, 1], [7, 9, 2]]);
    assert_eq!(req.cuts, [3, 10]);
    assert_eq!(req.absent, [[1, 2]]);
}
