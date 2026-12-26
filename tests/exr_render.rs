//! A display transform must never bake into an EXR coverage pass.
use exr::prelude::{FlatSamples, f16, read_first_flat_layer_from_file};
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

fn render(root: &Path, label: &str, extra: &[&str]) -> Value {
    let result = Command::new(env!("CARGO_BIN_EXE_rotoisfun"))
        .current_dir(root)
        .args([
            "render",
            "matte.roto",
            "--output",
            label,
            "--format",
            "exr",
            "--verify",
            "--check-temporal",
        ])
        .args(extra)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    serde_json::from_slice(&result.stdout).unwrap()
}

#[test]
fn linear_half_and_float_sequences_verify_every_split_and_single_channel() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let shot = json!({
        "version":1,"revision":0,"width":20,"height":10,"fps":24,"first":1001,"last":1003,
        "shapes":[
            {"id":"haze","channel":"mist","keys":{"1001":{"opacity":0.123456,"points":[
                {"p":[0,0]},{"p":[9,0]},{"p":[9,10]},{"p":[0,10]}]}}},
            {"id":"car","channel":"body","keys":{"1001":{"points":[
                {"p":[12,0]},{"p":[20,0]},{"p":[20,10]},{"p":[12,10]}]}}}
        ]
    });
    fs::write(root.join("matte.roto"), shot.to_string()).unwrap();
    let alpha = 0.123456_f32;
    let half = f16::from_f32(alpha).to_f32();
    assert_ne!(half, alpha);
    for (name, flags, full, single) in [
        ("combined", &[][..], false, false),
        ("float", &["--exr-float"][..], true, false),
        (
            "split",
            &["--exr-float", "--channel", "mist"][..],
            true,
            true,
        ),
        ("union", &["--channel", "alpha"][..], false, true),
    ] {
        let report = render(root, name, flags);
        assert_eq!(report["verified_files"], 3);
        assert_eq!(
            report["temporally_checked"].as_array().unwrap().len(),
            if single { 1 } else { 3 }
        );
        for f in 1001..=1003 {
            let file = root.join(name).join(format!("matte.{f}.exr"));
            let channels = read_first_flat_layer_from_file(file)
                .unwrap()
                .layer_data
                .channel_data
                .list;
            assert_eq!(channels.len(), if single { 4 } else { 6 });
            for channel in channels {
                let expected = if full { alpha } else { half };
                let values = match channel.name.to_string().as_str() {
                    "body.A" => [0.0, 0.0, 1.0],
                    "mist.A" => [expected, 0.0, 0.0],
                    "R" | "G" | "B" | "A" => {
                        [expected, 0.0, if name == "split" { 0.0 } else { 1.0 }]
                    }
                    other => panic!("unexpected channel {other}"),
                };
                let data = channel.sample_data;
                assert!(matches!(
                    (&data, full),
                    (FlatSamples::F32(_), true) | (FlatSamples::F16(_), false)
                ));
                let samples: Vec<_> = data.values_as_f32().collect();
                assert_eq!([samples[1], samples[10], samples[19]], values);
            }
        }
    }
}
