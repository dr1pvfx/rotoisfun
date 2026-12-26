use crate::model::*;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::OnceLock,
};

static ROOT: OnceLock<PathBuf> = OnceLock::new();
pub fn restrict(root: &Path) -> Result<()> {
    ensure!(root.is_dir(), "MCP root must be a directory");
    ROOT.set(root.canonicalize()?)
        .expect("one MCP root per process");
    Ok(())
}
pub fn resolve(path: &Path) -> Result<PathBuf> {
    let Some(root) = ROOT.get() else {
        return Ok(std::path::absolute(path)?);
    };
    let p = root.join(path);
    let mut existing = p.as_path();
    while !existing.try_exists()? {
        ensure!(
            existing.file_name().is_some() && existing.symlink_metadata().is_err(),
            "invalid path"
        );
        existing = existing.parent().context("missing parent")?;
    }
    ensure!(
        existing.canonicalize()?.starts_with(root),
        "path outside MCP root"
    );
    Ok(p)
}
fn project_path(path: &Path) -> Result<PathBuf> {
    ensure!(
        path.extension().is_some_and(|s| s == "roto"),
        "expected a .roto file"
    );
    let path = resolve(path)?;
    ensure!(!path.is_symlink(), "use the real .roto path");
    Ok(path)
}
pub fn load(path: &Path) -> Result<Project> {
    let path = project_path(path)?;
    let mut p: Project = serde_json::from_slice(
        &fs::read(&path).with_context(|| format!("reading {}", path.display()))?,
    )?;
    p.validate()?;
    for src in p
        .source
        .iter_mut()
        .chain(p.rasters.iter_mut().map(|r| &mut r.source))
    {
        let full = path.parent().unwrap().join(&*src);
        *src = resolve(&full)?
            .to_str()
            .context("non-UTF8 source path")?
            .to_owned();
    }
    Ok(p)
}
/// Separate, persistent lock file since committing replaces the project inode.
pub fn save(path: &Path, p: &mut Project, create: bool) -> Result<()> {
    p.validate()?;
    let path = project_path(path)?;
    let dir = path.parent().unwrap();
    fs::create_dir_all(dir)?;
    let lockpath = resolve(&path.with_extension("roto.lock"))?;
    let lock = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lockpath)?;
    lock.lock()?;
    if create {
        ensure!(!path.exists(), "project already exists");
    } else {
        let live = load(&path)?;
        ensure!(
            live.revision == p.revision,
            "revision conflict: expected {}, found {}. Reload before editing",
            p.revision,
            live.revision
        );
        p.revision += 1;
    }
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    // A shot tree can move together. Leave external dependencies absolute.
    let mut disk = p.clone();
    let real_dir = dir.canonicalize()?;
    for src in disk
        .source
        .iter_mut()
        .chain(disk.rasters.iter_mut().map(|r| &mut r.source))
    {
        let path = Path::new(src);
        if let Ok(local) = path
            .strip_prefix(dir)
            .or_else(|_| path.strip_prefix(&real_dir))
            && !local
                .components()
                .any(|c| c == std::path::Component::ParentDir)
        {
            *src = local.to_string_lossy().into_owned();
        }
    }
    serde_json::to_writer(&mut tmp, &disk)?;
    tmp.write_all(b"\n")?;
    tmp.as_file().sync_all()?;
    if create {
        tmp.persist_noclobber(path)?;
    } else {
        tmp.persist(path)?;
    }
    Ok(())
}
pub fn summary(p: &Project) -> Value {
    let shapes:Vec<_>=p.shapes.iter().map(|s|json!({"id":s.id,"channel":s.channel,"mode":s.mode,"enabled":s.enabled,"points":s.keys.first_key_value().unwrap().1.points.len(),"keys":s.keys.len(),"start":s.start,"end":s.end})).collect();
    let mut info = json!({"revision":p.revision,"width":p.width,"height":p.height,"first":p.first,"last":p.last,"fps":p.fps,"source":p.source,"brief":p.brief,"channels":p.channels(),"rasters":p.rasters,"shapes":shapes});
    if p.source
        .as_deref()
        .is_some_and(|s| s.to_ascii_lowercase().ends_with(".exr"))
    {
        info["color_warning"] = json!(
            "Direct EXR plate reads are unmanaged. Use ocio inspect and prepare before RGB previews, inference or tracking. See guide color."
        );
    }
    info
}
pub fn root() -> Option<&'static Path> {
    ROOT.get().map(PathBuf::as_path)
}
