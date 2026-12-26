use super::*;
use image::{GrayImage, Luma};
use std::fs;

fn request(params: Value) -> ReviewGif {
    let mut req =
        json!({"project":"a.roto","output":"out.gif","compare":"before","channel":"after"});
    for (name, value) in params.as_object().unwrap() {
        req[name] = value.clone();
    }
    serde_json::from_value(req).unwrap()
}

fn shot() -> Project {
    media::create(
        None,
        (Some(12), Some(8)),
        1001,
        Some(1005),
        Some(24.),
        String::new(),
    )
    .unwrap()
}

#[test]
fn center_track_holds_ends_and_interpolates_subpixel() {
    let p = shot();
    let (size, views) = request(json!({"window":[4,4],"track":[[1002,3,4],[1004,8,7]]}))
        .views(&p)
        .unwrap();
    assert_eq!(size, [4, 4]);
    assert_eq!(
        views.iter().map(|v| v.origin).collect::<Vec<_>>(),
        [[1., 2.], [1., 2.], [3.5, 3.5], [6., 4.], [6., 4.]]
    );
    for params in [
        json!({"track":[[1001,8,1],[1001,9,2]]}),
        json!({"points":[[1001,12,1]]}),
        json!({"points":[[1001,9,1]],"track":[[1003,4,4]]}),
        json!({"points":[[1001,9,2]],"window":[0,8]}),
        json!({"points":[[1001,9,2]],"first":1003}),
        json!({"crop":[11,0,2,2]}),
        json!({"crop":[u32::MAX,0,3,2]}),
    ] {
        assert!(request(params).views(&p).is_err());
    }
}

#[test]
fn points_use_distinct_windows_and_trim_at_handles() {
    let p = shot();
    let (_, views) = request(json!({"window":[4,4],"radius":2,"points":[[1001,0,0],[1005,11,7]]}))
        .views(&p)
        .unwrap();
    assert_eq!(
        views.iter().map(|v| v.frame).collect::<Vec<_>>(),
        [1001, 1002, 1003, 1003, 1004, 1005]
    );
    assert_eq!(views[2].origin, [0., 0.]);
    assert_eq!(views[3].origin, [8., 4.]);
    assert!(views[0].peak && views[5].peak && !views[2].peak);
}

#[test]
fn gif_decodes_all_panels_with_fractional_timing_and_never_clobbers() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("crop.roto");
    let output = dir.path().join("qc/review.gif");
    let mut p = shot();
    for (id, value) in [("before", 0), ("after", 255)] {
        let source = dir.path().join(format!("{id}.png"));
        GrayImage::from_pixel(12, 8, Luma([value])).save(&source)?;
        p.rasters.push(crate::model::Raster {
            id: id.into(),
            channel: id.into(),
            mode: Default::default(),
            enabled: true,
            first: 1001,
            last: 1005,
            source: source.to_string_lossy().to_string(),
            component: "luma".into(),
        });
    }
    p.source = Some(p.rasters[1].source.clone());
    store::save(&path, &mut p, true)?;
    let args =
        json!({"project":path,"output":output,"plate":true,"zoom":2,"gain":10,"crop":[2,1,6,6]});
    let result = request(args.clone()).run()?;
    assert_eq!(result["frames"], 5);
    assert_eq!(result["panel_size"], json!([12, 12]));
    let data = fs::read(&output)?;
    let mut gif = gif::Decoder::new(&data[..])?;
    assert_eq!([gif.width(), gif.height()], [660, 98]);
    assert_eq!(gif.repeat(), gif::Repeat::Infinite);
    let mut duration = 0;
    for _ in 0..5 {
        let frame = gif.read_next_frame()?.unwrap();
        duration += frame.delay;
        let row = 50 * frame.width as usize;
        assert_eq!(
            [87, 249, 411, 573].map(|x| frame.buffer[row + x]),
            [191, 0, 191, 251]
        );
    }
    assert!(gif.read_next_frame()?.is_none());
    assert_eq!(duration, 21); // exact 24 fps rounds to 0.21 s for five frames
    assert!(request(args).run().is_err());
    assert_eq!(fs::read(output)?, data);
    Ok(())
}

#[test]
fn missing_input_stops_without_partial_destination_and_guards_size() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("after.roto");
    let before = dir.path().join("before.roto");
    let output = dir.path().join("review.gif");
    let mut p = shot();
    let args = json!({"project":path,"reference":before,"output":output,"channel":"alpha","compare":"alpha"});
    p.source = Some(
        dir.path()
            .join("plate.####.png")
            .to_string_lossy()
            .to_string(),
    );
    store::save(&path, &mut p, true)?;
    store::save(&before, &mut p, true)?;
    let mut req = request(args.clone());
    req.plate = true;
    GrayImage::new(12, 8).save(dir.path().join("plate.1001.png"))?;
    assert!(req.run().unwrap_err().to_string().contains("1002"));
    assert!(!output.exists());
    assert!(display::Layout::new([1920, 1080], &request(json!({"zoom":16}))).is_err());
    assert!(display::Layout::new([12, 8], &request(json!({"zoom":0}))).is_err());
    // Default review contains no plate and should never try to decode it.
    assert_eq!(request(args).run()?["plate"], false);
    Ok(())
}
