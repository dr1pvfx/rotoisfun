use crate::{media, model::Project, render, store};
use anyhow::{Context, Result, bail, ensure};
use std::{io::Read, path::Path};
use tiny_http::{Header, Method, Request, Response, Server};
const HTML: &str = include_str!("../ui/index.html");
const CSS: &str = include_str!("../ui/style.css");
const JS: &str = include_str!("../ui/app.js");

// Channel identifiers, review modes and revisions contain only unreserved ASCII.
fn query<'a>(url: &'a str, name: &str) -> Option<&'a str> {
    let (_, query) = url.split_once('?')?;
    query
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .find_map(|(key, value)| (key == name).then_some(value))
}

fn handle(req: &mut Request, path: &Path, route: &str) -> Result<(&'static str, Vec<u8>)> {
    if req.method() == &Method::Post && route == "project" {
        ensure!(
            req.headers().iter().any(|h| h.field.equiv("Content-Type")
                && h.value.as_str().split(';').next() == Some("application/json")),
            "JSON required"
        );
        let mut data = vec![];
        req.as_reader().take(128 << 20).read_to_end(&mut data)?;
        let mut next: Project = serde_json::from_slice(&data)?;
        let prev = store::load(path)?;
        ensure!(
            next.revision == prev.revision,
            "revision conflict: reload the project"
        );
        // Source paths are controlled only through CLI/MCP.
        ensure!(
            next.source == prev.source
                && next.rasters.len() == prev.rasters.len()
                && next
                    .rasters
                    .iter()
                    .zip(prev.rasters)
                    .all(|(a, b)| a.source == b.source),
            "cannot relink media from browser"
        );
        store::save(path, &mut next, false)?;
        return Ok(("application/json", serde_json::to_vec(&next)?));
    }
    ensure!(req.method() == &Method::Get, "GET required");
    match route {
        "" => Ok(("text/html; charset=utf-8", HTML.as_bytes().into())),
        "app.js" => Ok(("text/javascript; charset=utf-8", JS.as_bytes().into())),
        "style.css" => Ok(("text/css; charset=utf-8", CSS.as_bytes().into())),
        "project" => Ok(("application/json", serde_json::to_vec(&store::load(path)?)?)),
        _ => {
            let (kind, f) = route.split_once('/').context("unknown route")?;
            let f = f.parse::<i32>()?;
            let p = store::load(path)?;
            p.range(f, f)?;
            let bytes = match kind {
                "frame" => media::preview(&p, f, "plate", "alpha", 0, 1, 0.)?.1,
                "matte" => {
                    if let Some(rev) = query(req.url(), "rev") {
                        ensure!(
                            p.revision == rev.parse::<u64>()?,
                            "revision conflict: reload the project"
                        );
                    }
                    let channel = query(req.url(), "channel").unwrap_or("alpha");
                    if let Some(view) = query(req.url(), "view") {
                        ensure!(
                            matches!(
                                view,
                                "edges"
                                    | "density"
                                    | "inverse"
                                    | "black"
                                    | "white"
                                    | "gray"
                                    | "checker"
                                    | "split"
                            ),
                            "unknown matte review view"
                        );
                        media::preview(&p, f, view, channel, 0, 1, 0.)?.1
                    } else {
                        let r = render::render(&p, f as f64, 1, 0.)?;
                        let bytes: Vec<_> = r
                            .plane(channel)?
                            .iter()
                            .flat_map(|a| [255, 255, 255, (a * 255.).round() as u8])
                            .collect();
                        media::png(&bytes, p.width, p.height, image::ExtendedColorType::Rgba8)?
                    }
                }
                _ => bail!("unknown route"),
            };
            Ok(("image/png", bytes))
        }
    }
}

fn respond(mut req: Request, path: &Path, host: &str, prefix: &str) {
    let url = req.url().split('?').next().unwrap_or_default().to_owned();
    if !url.starts_with(prefix)
        || !req
            .headers()
            .iter()
            .any(|h| h.field.equiv("Host") && h.value.as_str() == host)
    {
        let _ = req.respond(Response::empty(404));
        return;
    }
    let (status, mime, body) = match handle(&mut req, path, &url[prefix.len()..]) {
        Ok((mime, b)) => (200, mime, b),
        Err(e) => {
            let status = if e.to_string().contains("revision conflict") {
                409
            } else {
                400
            };
            let body = serde_json::json!({"error":format!("{e:#}")})
                .to_string()
                .into_bytes();
            (status, "application/json", body)
        }
    };
    let mut response = Response::from_data(body).with_status_code(status);
    for (name, value) in [
        ("Content-Type", mime),
        ("Cache-Control", "no-store"),
        ("Referrer-Policy", "no-referrer"),
        ("X-Content-Type-Options", "nosniff"),
        (
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; frame-ancestors 'none'",
        ),
    ] {
        response.add_header(Header::from_bytes(name, value).unwrap());
    }
    let _ = req.respond(response);
}

pub fn serve(path: &Path, port: u16) -> Result<()> {
    store::load(path)?;
    let server = Server::http(("127.0.0.1", port)).map_err(|e| anyhow::anyhow!("{e}"))?;
    let host = server.server_addr().to_string();
    let prefix = format!("/{}/", uuid::Uuid::new_v4().simple());
    println!("http://{host}{prefix}");
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for req in server.incoming_requests() {
                    respond(req, path, &host, &prefix)
                }
            });
        }
    });
    Ok(())
}
