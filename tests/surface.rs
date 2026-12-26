//! Analytic planes exercise exported pixels without weights, Python or a GPU.
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Command, Output, Stdio},
};
const BIN: &str = env!("CARGO_BIN_EXE_rotoisfun");

fn shot(d: &Path) -> Value {
    let p =
        json!({"version":1,"revision":0,"width":64,"height":48,"fps":24,"first":1001,"last":1002});
    fs::write(d.join("shot.roto"), p.to_string()).unwrap();
    let frames:Vec<_>=(0..2).map(|k|{
        // A four-pixel horizontal translation. The left section has negative relative depth.
        let x=(k*4) as f32;
        json!({"frame":1001+k,"camera":{"projection":"orthographic","fx":1,"fy":1,"cx":0,"cy":0},
            "vertices":[[x,0,-1],[x+40.,0,-1],[x,40,-1],[x+40.,40,-1]]})
    }).collect();
    let data = json!({"version":1,"provider":"plane","width":64,"height":48,"frames":frames,
        "triangles":[[0,1,2],[1,3,2]],"uv":[[0,1],[1,1],[0,0],[1,0],[1,1],[0,0]],
        "uv_triangles":[[0,1,2],[4,3,5]]});
    save(d, &data);
    data
}
fn save(d: &Path, v: &Value) {
    fs::write(d.join("mesh.json"), v.to_string()).unwrap();
}
fn run(d: &Path, options: &str) -> Output {
    Command::new(BIN)
        .current_dir(d)
        .args([
            "surface",
            "shot.roto",
            "--mesh",
            "mesh.json",
            "--output",
            "render",
        ])
        .args(options.split_ascii_whitespace())
        .output()
        .unwrap()
}
fn success(d: &Path, options: &str) -> Value {
    let r = run(d, options);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    serde_json::from_slice(&r.stdout).unwrap()
}
fn plane(d: &Path, name: &str, channel: &str) -> Vec<f32> {
    exr::prelude::read_first_flat_layer_from_file(d.join("render").join(name))
        .unwrap()
        .layer_data
        .channel_data
        .list
        .iter()
        .find(|c| c.name.to_string() == channel)
        .unwrap()
        .sample_data
        .values_as_f32()
        .collect()
}
fn close(a: f32, b: f32) {
    assert!((a - b).abs() < 2e-5, "{a} != {b}");
}

#[test]
fn animated_uv_normals_reference_and_inverse_map() {
    let temp = tempfile::tempdir().unwrap();
    let d = temp.path();
    shot(d);
    let r = success(d, "--obj --atlas 64");
    assert_eq!(r["maps"]["visible_samples"], 3200);
    assert_eq!(r["maps"]["reference_visible_samples"], 3200);
    assert_eq!(r["coordinates"]["export_z_offset"], 2.);
    let at = |s| plane(d, "surface.1002.exr", s)[10 * 64 + 14];
    close(at("R"), 0.);
    close(at("G"), 0.);
    close(at("B"), 1.);
    close(at("uv.R"), 10.5 / 40.);
    close(at("uv.G"), 1. - 10.5 / 40.);
    close(at("Z"), -1.);
    close(at("st.R"), 10.5 / 64.);
    close(at("st.G"), 1. - 10.5 / 48.);
    close(plane(d, "surface.1002.exr", "A")[0], 0.);
    let inv = |s| plane(d, "unwrap.1002.exr", s)[15 * 64 + 15];
    close(inv("R"), (4. + 40. * 15.5 / 64.) / 64.);
    close(inv("G"), 1. - (40. * 15.5 / 64.) / 48.);
    close(inv("A"), 1.);
    let obj = fs::read_to_string(d.join("render/mesh.1002.obj")).unwrap();
    assert!(obj.contains("f 2/5 4/4 3/6"));
    let usd = fs::read_to_string(d.join("render/surface.usda")).unwrap();
    assert!(
        usd.contains("def Camera") && usd.contains("1002: [(4,") && usd.contains("faceVarying")
    );
    assert!(!run(d, "").status.success());
}

#[test]
fn tilted_perspective_plane_uses_reciprocal_depth() {
    let temp = tempfile::tempdir().unwrap();
    let d = temp.path();
    let mut m = shot(d);
    m["frames"] = json!([{"frame":1001,"camera":{"projection":"perspective","fx":40,"fy":40,"cx":0,"cy":0},
        "vertices":[[0,0,1],[2,0,2],[0,1,1],[2,2,2]]}]);
    save(d, &m);
    success(d, "--last 1001");
    let at = |s| plane(d, "surface.1001.exr", s)[4 * 64 + 15];
    let u = 15.5 / 40.;
    close(at("Z"), 1. / (1. - u / 2.));
    close(at("uv.R"), u / (2. - u));
    close(at("st.R"), 15.5 / 64.);
    close(at("st.G"), 1. - 4.5 / 48.);
    close(at("R"), 1. / 5f32.sqrt());
    close(at("B"), 2. / 5f32.sqrt());
}

#[test]
fn occluded_reference_cannot_supply_a_cleanup() {
    let temp = tempfile::tempdir().unwrap();
    let d = temp.path();
    let mut m = shot(d);
    m["triangles"] = json!([[0, 1, 2], [3, 4, 5]]);
    m["uv_triangles"] = json!([[0, 1, 2], [0, 1, 2]]);
    for k in 0..2 {
        let z = if k == 0 { 3.25 } else { 1. };
        m["frames"][k]["vertices"] = json!([
            [0, 0, 3],
            [40, 0, 3],
            [0, 40, 3],
            [0, 0, z],
            [40, 0, z],
            [0, 40, z]
        ]);
    }
    save(d, &m);
    success(d, "");
    close(plane(d, "surface.1002.exr", "A")[64 + 1], 1.);
    close(plane(d, "surface.1002.exr", "Z")[64 + 1], 1.);
    close(plane(d, "surface.1002.exr", "st.B")[64 + 1], 0.);
}

#[test]
fn invalid_topology_projection_and_gaps_are_atomic() {
    let temp = tempfile::tempdir().unwrap();
    let d = temp.path();
    let base = shot(d);
    for field in [
        "/frames/0/camera/fx",
        "/frames/0/frame",
        "/triangles/0/0",
        "/uv_triangles/1/1",
        "/uv/0/0",
    ] {
        let mut m = base.clone();
        *m.pointer_mut(field).unwrap() = if field.ends_with("fx") {
            json!(0)
        } else {
            json!(9999)
        };
        save(d, &m);
        assert!(!run(d, "").status.success());
        assert_eq!(fs::read_dir(d).unwrap().count(), 2);
    }
    let mut m = base;
    m.as_object_mut().unwrap().remove("uv_triangles");
    m.as_object_mut().unwrap().remove("uv");
    save(d, &m);
    for args in [
        "--atlas 64",
        "--atlas 8",
        "--reference 2000",
        "--channel missing",
        "--solver unregistered",
    ] {
        assert!(!run(d, args).status.success());
        assert!(!d.join("render").exists());
    }
    assert_eq!(success(d, "--no-maps")["uv_source"], "reference_projection");
}

#[test]
fn mcp_discovery_and_shot_root_both_apply() {
    let t = tempfile::tempdir().unwrap();
    let root = t.path().join("root");
    fs::create_dir(&root).unwrap();
    shot(&root);
    shot(t.path());
    let mut child = Command::new(BIN)
        .args(["mcp", "--root"])
        .arg(&root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut tx = child.stdin.take().unwrap();
    let mut rx = BufReader::new(child.stdout.take().unwrap());
    let mut rpc = |id: i32, method: &str, params: Value| -> Value {
        let mut m = json!({"jsonrpc":"2.0","method":method,"params":params});
        if id != 0 {
            m["id"] = json!(id);
        }
        writeln!(tx, "{m}").unwrap();
        tx.flush().unwrap();
        if id == 0 {
            return Value::Null;
        }
        let mut line = String::new();
        rx.read_line(&mut line).unwrap();
        serde_json::from_str::<Value>(&line).unwrap()["result"].take()
    };
    rpc(
        1,
        "initialize",
        json!({"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"surface-test","version":"1"}}),
    );
    rpc(0, "notifications/initialized", json!({}));
    let tools = rpc(2, "tools/list", json!({}));
    assert!(
        tools["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == "surface")
    );
    for (i, (mesh, output)) in [
        ("../mesh.json", "renders"),
        ("mesh.json", "../out"),
        ("mesh.json", "ok"),
    ]
    .into_iter()
    .enumerate()
    {
        let r = rpc(
            3 + i as i32,
            "tools/call",
            json!({"name":"surface","arguments":{"project":"shot.roto","mesh":mesh,"output":output,"no_maps":true}}),
        );
        if i < 2 {
            assert_eq!(r["isError"], true);
        } else {
            assert_eq!(r["structuredContent"]["frames"], 2);
        }
    }
    assert!(!t.path().join("out").exists());
    assert!(root.join("ok/surface.usda").is_file());
    drop(tx);
    assert!(child.wait().unwrap().success());
}

#[test]
fn fallback_uv_projects_each_point_and_soft_skin_mask_stays_straight() {
    let temp = tempfile::tempdir().unwrap();
    let d = temp.path();
    let mut m = shot(d);
    m.as_object_mut().unwrap().remove("uv_triangles");
    m.as_object_mut().unwrap().remove("uv");
    m["frames"] = json!([{"frame":1001,"camera":{"projection":"perspective","fx":40,"fy":40,"cx":0,"cy":0},
        "vertices":[[0,0,1],[2,0,2],[0,1,1],[2,2,2]]}]);
    save(d, &m);
    let mut proj: Value = serde_json::from_slice(&fs::read(d.join("shot.roto")).unwrap()).unwrap();
    proj["rasters"] = json!([{"id":"mask","channel":"skin","first":1001,"last":1001,"source":"skin.png","component":"luma"}]);
    fs::write(d.join("shot.roto"), proj.to_string()).unwrap();
    image::GrayImage::from_pixel(64, 48, image::Luma([128]))
        .save(d.join("skin.png"))
        .unwrap();
    success(d, "--last 1001 --channel skin");
    let at = |s| plane(d, "surface.1001.exr", s)[4 * 64 + 15];
    close(at("uv.R"), 15.5 / 64.);
    close(at("uv.G"), 1. - 4.5 / 48.);
    close(at("A"), 128. / 255.);
    close(at("st.B"), 128. / 255.);
    close(at("B"), 2. / 5f32.sqrt());
}
