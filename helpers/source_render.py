"""Reopen the original float picture for an already checked, staged roto render."""

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import OpenImageIO as oiio
import grade_exr
import grade_prep as media
import ocio_plate
import model_color


def checked_mapping(req, source, *, return_manifest=False):
    if not req.get("manifest"):
        if (source.parent / ".rotoisfun-proxy").exists():
            raise ValueError("Missing color manifest. Restore the original plate mapping")
        return None, None
    path = media.local(req["manifest"])
    media.require(
        path.parent == source.parent.resolve() and path.stat().st_size <= 256 * 1024 * 1024,
        "Invalid model manifest",
    )
    doc = json.loads(path.read_text(encoding="utf-8"))
    media.require(
        doc["schema"] == 1
        and doc["format"] == "RGB16 PNG"
        and doc["width"] == req["width"]
        and doc["height"] == req["height"],
        "Wrong plate manifest or display size",
    )
    mapping = doc["mapping"]
    lo, hi = req["first"] - doc["first"], req["last"] - doc["first"]
    media.require(0 <= lo <= hi < len(mapping), "Requested frames outside source manifest")
    rows = mapping[lo : hi + 1]
    seq = media.pattern(source.parent, source.name)
    for frame, row in enumerate(rows, req["first"]):
        proxy = media.file_at(seq, frame)
        media.require(
            row["frame"] == frame and proxy.name == row["file"] and proxy.parent == path.parent,
            "Wrong proxy frame mapping",
        )
        with proxy.open("rb") as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        media.require(digest.hexdigest() == row["sha256"], f"Model proxy changed at {frame}")
        src = media.local(row["input"])
        media.require(
            src.parent != proxy.parent and not (src.parent / ".rotoisfun-proxy").exists(),
            "Nested model proxies cannot supply the source picture",
        )
        if "input_size" in row:
            stat = src.stat()
            media.require(
                (stat.st_size, stat.st_mtime_ns) == (row["input_size"], row["input_mtime_ns"]),
                f"Original changed at {frame}. Prepare a new shot",
            )
    return rows, doc if return_manifest else doc.get("model_view", {})


def original_frames(req):
    source = Path(req["source"])
    media.require(source.is_absolute(), "Expected an absolute working plate")
    rows, view = checked_mapping(req, source)
    seq = media.pattern(source.parent, source.name)
    first, last = req["first"], req["last"]
    path = media.local(rows[0]["input"]) if rows else media.file_at(seq, first)
    source_space = model_color.master_tag(view) if view else None
    if path.suffix.lower() in media.MOVIES:
        meta = media.probe_movie(path)
        if not view and meta.get("transfer") == "bt709" and meta.get("primaries") in (None, "bt709"):
            source_space = model_color.DISPLAY
        media.check_window(meta["display_window"])
        start = rows[0]["decode_index"] if rows else first - req["project_first"]
        media.require(type(start) is int and 0 <= start <= 100_000_000, "Invalid movie decode index")
        if rows:
            media.require(
                all(
                    row["input"] == str(path) and row["decode_index"] == start + i
                    for i, row in enumerate(rows)
                ),
                "Discontinuous movie mapping",
            )
        with closing(media.movie_frames(path, meta, start, start + last - first)) as samples:
            for pixels in samples:
                yield pixels, meta, source_space
        return
    for frame in range(first, last + 1):
        row = rows[frame - first] if rows else None
        path = media.local(row["input"]) if row else media.file_at(seq, frame)
        raw = grade_exr.read_source(
            path, subimage=row["subimage"] if row else 0, channels=row["channels"] if row else None
        )
        info = raw[1]
        if row:
            media.require(
                all(
                    info[k] == row[k] for k in ("display_window", "data_window", "part", "pixel_aspect")
                ),
                f"Plate geometry or part changed at {frame}",
            )
        yield raw, info, source_space


def matte_planes(path, channel, width, height):
    # The Rust renderer has already checked these numeric planes. Named
    # coverage is independent of the source's original alpha association.
    with ocio_plate.open_image(path) as inp:
        spec = inp.spec()
        names = list(spec.channelnames)
        media.require(
            (spec.width, spec.height) == (width, height) and "A" in names,
            "Unexpected staged matte geometry or channels",
        )
        data = inp.read_image(oiio.FLOAT)
        media.require(data is not None, "Could not read checked matte planes")
        planes = {channel or "alpha": data[:, :, names.index("A")]}
        if not channel:
            planes.update({k[:-2]: data[:, :, i] for i, k in enumerate(names) if k.endswith(".A")})
        return planes


def run(req):
    root = Path(req["stage"]).resolve(strict=True)
    total = 0
    report = None
    with closing(original_frames(req)) as source:
        for frame, (decoded, info, space) in enumerate(source, req["first"]):
            x, y, w, h = info["display_window"]
            aspect = info["pixel_aspect"]
            media.require(
                (w, h) == (req["width"], req["height"]), "Original and matte dimensions differ"
            )
            media.require(
                req.get("origin") in (None, [x, y])
                and (req.get("pixel_aspect") is None or abs(req["pixel_aspect"] - aspect) < 1e-6),
                "Explicit EXR geometry conflicts with original",
            )
            staged = media.local(root / f"matte.{frame:04d}.exr")
            masks = matte_planes(staged, req.get("channel"), w, h)
            replacement = root / f"picture.{frame:04d}.exr"
            result = grade_exr.write_frame(
                replacement,
                masks,
                source=decoded,
                source_space=space,
                precision="float" if req["float"] else "half",
                origin=(x, y),
                pixel_aspect=aspect,
                fps=req["fps"],
                verify=True,
            )
            record = dict(
                origin=[x, y],
                pixel_aspect=aspect,
                channels=result["channels"],
                source_rgba=True,
                float=req["float"],
            )
            media.require(report is None or report == record, "Inconsistent master planes or geometry")
            report = record
            total += result["verified_files"]
            replacement.replace(staged)
            del masks, decoded
    media.require(total == req["last"] - req["first"] + 1, "Incomplete source render")
    return dict(report, verified_files=total)


if __name__ == "__main__":
    try:
        oiio.attribute("threads", 4)
        oiio.attribute("try_all_readers", 0)
        print(json.dumps(run(json.load(sys.stdin)), allow_nan=False))
    except Exception as exc:
        raise SystemExit(f"Source render: {str(exc)[:2048]}") from None
