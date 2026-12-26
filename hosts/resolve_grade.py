#!/usr/bin/env python3
"""Read the active Resolve edit and add verified external matte references.

Run inside Resolve with run(request, resolve) or externally with --stdio.
No dependency beyond Python 3 and the Resolve scripting module.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from collections import Counter
from fractions import Fraction


MOVIES = {".mov", ".mp4", ".mxf", ".mkv", ".avi", ".m4v", ".webm", ".mpg", ".mpeg"}
IMAGES = {".exr", ".dpx", ".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".webp"}
RANGE = re.compile(r"\[(\d+)-(\d+)\]$")
LIMIT = 1_000_001


def require(test, message):
    if not test:
        raise ValueError(message)


def text(value, field):
    require(isinstance(value, str) and value.strip(), f"Missing {field}")
    return value


def whole(value, field):
    if isinstance(value, str) and re.fullmatch(r"-?\d+(?:\.0+)?", value.strip()):
        value = int(value.split(".")[0])
    require(type(value) in (float, int) and int(value) == value, f"Missing or fractional {field}")
    return int(value)


def rate(value):
    # Resolve can expose a nominal decimal or a drop-frame suffix.
    token = re.sub(r"\s*(?:DF|NDF)$", "", str(value).strip(), flags=re.I)
    fps = float(Fraction(token))
    require(math.isfinite(fps) and 0 < fps <= 1000, "Invalid frame rate")
    for nominal in (24, 30, 48, 60, 120):
        actual = nominal * 1000 / 1001
        if abs(actual - fps) < .0006 or (nominal == 24 and fps == 23.98):
            return actual
    return fps


def same_rate(a, b):
    return abs(rate(a) - rate(b)) < .000001


def rows(value, field):
    if isinstance(value, dict):
        value = list(value.values())
    require(isinstance(value, (tuple, list)), f"Resolve did not return {field}")
    return value


def uid(obj):
    return text(obj.GetUniqueId(), "Resolve unique ID")


def active(resolve):
    manager = resolve.GetProjectManager()
    project = manager.GetCurrentProject() if manager else None
    require(project, "Open a Resolve project first")
    timeline = project.GetCurrentTimeline()
    require(timeline, "Open a timeline in Resolve first")
    return project, timeline


def source_path(props, count):
    """Return canonical pattern and first file number, never a timecode."""
    path = Path(text(props.get("File Path"), "original File Path"))
    require(path.is_absolute(), "Original file needs an absolute local path")
    path = path.parent.resolve(strict=True) / path.name
    if path.suffix.lower() in MOVIES:
        require("#" not in str(path), "Movie path contains a sequence token")
        return str(path), 0
    require(path.suffix.lower() in IMAGES, "Unsupported input container or nested timeline")
    stem = path.stem
    numbers = RANGE.search(stem)
    token = re.search(r"(#+|%0(\d+)d)$", stem)
    if numbers:
        low, high = map(int, numbers.groups())
        require(high - low + 1 == count, "Sequence range disagrees with clip duration")
        width, prefix = len(numbers[1]), stem[:numbers.start()]
    elif token:
        low = whole(props.get("Start"), "first file number for sequence")
        width = int(token[2]) if token[2] else len(token[1])
        prefix = stem[:token.start()]
    elif count == 1:
        return str(path), 0
    else:
        suffix = re.search(r"(\d+)$", stem)
        require(suffix, "Still or sequence needs an explicit numbered path")
        low, width, prefix = int(suffix[1]), len(suffix[1]), stem[:suffix.start()]
        require(whole(props.get("Start"), "first sequence frame") == low,
                "Ambiguous sequence origin. Use Resolve's consolidated file range")
    require(1 <= width <= 12 and low >= 0 and "#" not in str(path.parent / prefix),
            "Unsupported sequence numbering")
    return str(path.with_name(prefix + "#" * width + path.suffix)), low


def numbered(pattern, n):
    return Path(re.sub(r"#+", lambda m: str(n).zfill(len(m[0])), pattern))


def source_stamp(path, first, last):
    # Metadata fingerprint catches ordinary in-place replacements without reading
    # every byte of a camera original. This is intentionally not a content hash.
    digest = hashlib.sha256()
    for n in range(first, last + 1) if "#" in path else [first]:
        frame = numbered(path, n)
        require(frame.is_file(), f"Offline or missing source {frame}")
        info = frame.stat()
        require(info.st_size, f"Empty source {frame}")
        digest.update(f"{info.st_size} {info.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def shot(item, track, fps, enabled):
    require(enabled is True and item.GetClipEnabled() is True, "Disabled track or clip")
    media = item.GetMediaPoolItem()
    require(media, "Generator, offline clip or missing pool item")
    props = media.GetClipProperty()
    require(isinstance(props, dict), "Unavailable clip properties")
    kind = str(props.get("Type", "")).lower()
    require(not any(k in kind for k in ("compound", "multicam", "timeline", "fusion", "generator", "subclip")),
            "Render nested, subclip or generated content first")
    require(same_rate(props.get("FPS"), fps), "Mixed rates need a timeline-rate plate")
    count = whole(props.get("Frames"), "media frame count")
    source, origin = source_path(props, count)
    size = re.fullmatch(r"(\d+)\s*[xX×]\s*(\d+)", str(props.get("Resolution", "")).strip())
    require(size and min(map(int, size.groups())) > 0, "Missing source resolution")
    start = whole(item.GetStart(True), "record in")
    end = whole(item.GetEnd(True), "record out")
    duration = whole(item.GetDuration(True), "duration")
    require(0 < duration <= LIMIT and end == start + duration, "Ambiguous record trim")
    left = whole(item.GetLeftOffset(True), "left offset")
    right = whole(item.GetRightOffset(True), "right offset")
    source_in = whole(item.GetSourceStartFrame(), "source in")
    source_out = whole(item.GetSourceEndFrame(), "source out")
    require(left >= 0 and right >= 0 and left + duration + right == count
            and source_in in (left, origin + left) and source_out - source_in == duration,
            "Ambiguous source trim or retime. Render a constant-rate plate")
    properties = item.GetProperty() or {}
    require(isinstance(properties, dict), "Missing item properties")
    for key in ("Speed", "SpeedChange"):
        if key in properties:
            require(float(str(properties[key]).rstrip("%")) == 100, "Retime needs a rendered plate")
    require(not any(properties.get(x) for x in ("Reverse", "ReverseSpeed", "FreezeFrame")),
            "Reverse or freeze needs a rendered plate")
    first = origin + left
    last = first + duration - 1
    record = dict(id=uid(item), media_id=text(media.GetMediaId(), "media ID"),
                  pool_item_id=uid(media), name=str(item.GetName() or media.GetName()),
                  source=source, first=first, last=last, source_first=origin,
                  source_last=origin + count - 1, record_first=start, record_last=end - 1,
                  track=track, fps=fps, width=int(size[1]), height=int(size[2]),
                  source_stamp=source_stamp(source, first, last))
    return record, media


def scan(resolve):
    project, timeline = active(resolve)
    fps = rate(timeline.GetSetting("timelineFrameRate") or project.GetSetting("timelineFrameRate"))
    inventory = dict(version=1, project_id=uid(project), timeline_id=uid(timeline),
                     fps=fps, timeline_first=whole(timeline.GetStartFrame(), "timeline start"),
                     shots=[], unsupported=[], guidance=[
                         "Inclusive file numbers or zero-based movie frames. Record frames are absolute.",
                         "Inspect speed ramps, transitions, transforms, Fusion and offline media manually.",
                         "The SDK cannot prove the per-frame mapping or set an external matte offset."])
    media = {}
    for track in range(1, timeline.GetTrackCount("video") + 1):
        enabled = timeline.GetIsTrackEnabled("video", track)
        for item in rows(timeline.GetItemListInTrack("video", track), "video clips"):
            entry = dict(track=track)
            try:
                entry.update(id=uid(item), name=str(item.GetName() or ""))
                record, mp = shot(item, track, fps, enabled)
            except (ValueError, TypeError, OSError, AttributeError, RuntimeError,
                    ZeroDivisionError, OverflowError) as exc:
                inventory["unsupported"].append(dict(entry, reason=str(exc)))
                continue
            inventory["shots"].append(record)
            media[record["id"]] = mp
    ids = [r["id"] for r in inventory["shots"] + inventory["unsupported"] if "id" in r]
    require(len(ids) == len(set(ids)), "Duplicate timeline clip ID")
    inventory["shots"].sort(key=lambda s: (s["record_first"], s["track"], s["id"]))
    return inventory, project.GetMediaPool(), media


def inventory(resolve):
    return scan(resolve)[0]


def under(path, root):
    path = path.resolve(strict=True)
    require(path == root or root in path.parents, "Path escapes the allowed delivery root")
    return path


def exr_check(path, size, master, fps):
    """Bounded header check. The renderer verifies pixels separately."""
    with path.open("rb") as file:
        def token():
            result = bytearray()
            while len(result) <= 255:
                c = file.read(1)
                if c == b"\0":
                    return bytes(result)
                if not c:
                    break
                result.extend(c)
            raise ValueError(f"Invalid EXR header in {path}")

        require(file.read(4) == b"v/1\x01", f"Invalid EXR signature in {path}")
        version = int.from_bytes(file.read(4), "little")
        require(version & 255 == 2 and not version & 0x1800, "Expected flat, single-part EXR")
        headers = {}
        while True:
            name = token()
            if not name:
                break
            kind = token()
            length = int.from_bytes(file.read(4), "little")
            require(file.tell() + length <= 4 * 1024 * 1024, "Oversized EXR header")
            value = file.read(length)
            require(len(value) == length and name not in headers, "Malformed EXR header")
            headers[name] = (kind, value)
        def window(key):
            kind, data = headers.get(key, (None, b""))
            require(kind == b"box2i" and len(data) == 16, f"Invalid EXR window in {path}")
            return struct.unpack("<4i", data)

        x, y, right, bottom = window(b"displayWindow")
        x0, y0, x1, y1 = window(b"dataWindow")
        require((right - x + 1, bottom - y + 1) == size and x0 <= x and y0 <= y
                and x1 >= right and y1 >= bottom, f"EXR window mismatch in {path}")
        if b"framesPerSecond" in headers:
            kind, data = headers[b"framesPerSecond"]
            require(kind == b"rational" and len(data) == 8, "Invalid EXR frame rate")
            require(same_rate(Fraction(*struct.unpack("<iI", data)), fps), "EXR rate mismatch")
        kind, data = headers.get(b"channels", (None, b""))
        channels = set()
        while len(data) > 1:
            stop = data.find(b"\0")
            require(stop > 0 and stop + 17 <= len(data), "Invalid EXR channel list")
            channels.add(data[:stop])
            data = data[stop + 17:]
        required = {b"A"} if master else {b"R", b"G", b"B"}
        require(kind == b"chlist" and data == b"\0" and channels >= required,
                f"Missing required EXR planes in {path}")
        require(len(file.read(9)) == 9, f"Missing EXR pixel data in {path}")
        return x, y, channels


def carrier(matte, shot_info, root, storage):
    name = text(matte.get("name"), "matte name")
    pattern = Path(text(matte.get("pattern"), "matte pattern"))
    require(not pattern.is_absolute() and ".." not in pattern.parts and "#" not in str(pattern.parent),
            "Use a relative sequence path inside the delivery folder")
    match = re.fullmatch(r"([^#]*)(#{1,12})(\.exr)", pattern.name, flags=re.I)
    require(match, "Use a single #### frame token before .exr")
    first, last = matte.get("first"), matte.get("last")
    visible = shot_info["first"], shot_info["last"]
    full = shot_info["source_first"], shot_info["source_last"]
    require(type(first) is int and type(last) is int and (first, last) in (visible, full)
            and 0 <= last - first < LIMIT, "Matte must cover the exact edit or the complete source")
    parent = under(root / pattern.parent, root)
    size = shot_info["width"], shot_info["height"]
    report = shot_info.get("grading", {})
    expected = None
    if "channels" in report:
        expected = ({text(k, "grading channel").encode() for k in report["channels"]}
                    if name == "master" else {b"R", b"G", b"B", b"A"})
    baseline = None
    for n in range(first, last + 1):
        p = parent / numbered(pattern.name, n)
        require(not p.is_symlink() and under(p, root).is_file(), f"Missing or linked matte {p}")
        geometry = exr_check(p, size, name == "master", shot_info["fps"])
        if expected is not None:
            require(geometry[2] == expected, f"EXR channels disagree with the grading report in {p}")
        if "origin" in report:
            require(list(geometry[:2]) == report["origin"], f"EXR origin differs from delivery in {p}")
        require(baseline is None or geometry == baseline, f"EXR origin or channels changed at {n}")
        baseline = geometry

    # Use the actual grouped entry from Media Storage. Guessing a path from
    # the first file can turn the sequence into an accidental single still.
    a, b = str(first).zfill(len(match[2])), str(last).zfill(len(match[2]))
    names = {match[1] + f"[{a}-{b}]" + match[3]}
    if first == last:
        names.add(match[1] + a + match[3])
    listed = rows(storage.GetFileList(str(parent)), "Media Storage listings")
    candidates = []
    for value in listed:
        path = Path(text(value, "media listing"))
        if path.name in names and (path.parent == Path(".") or path.parent.resolve() == parent):
            candidates.append(parent / path.name)
    require(len(candidates) == 1, f"Resolve must list one exact sequence for {pattern}. "
            "Check Media Storage access, sequence grouping, frame range and stray frames")
    return str(candidates[0])


def timeline_paths(pool):
    queue = [pool.GetRootFolder()]
    visited = set()
    paths = []
    while queue:
        folder = queue.pop()
        identity = uid(folder)
        require(identity not in visited, "Ambiguous media folder tree")
        visited.add(identity)
        for matte in rows(pool.GetTimelineMatteList(folder), "timeline matte list"):
            paths.append(text(matte.GetClipProperty("File Path"), "timeline matte path"))
        queue.extend(rows(folder.GetSubFolderList(), "media folder list"))
    return paths


def registered(pool, media, mode, path):
    existing = (rows(pool.GetClipMatteList(media), "clip matte list")
                if mode == "clip" else timeline_paths(pool))
    target = Path(path)
    group = RANGE.search(target.stem)
    found = 0
    for value in existing:
        item = Path(text(value, "registered matte path"))
        require(item.is_absolute(), "Resolve returned a relative matte path")
        if item.parent.resolve() != target.parent.resolve():
            continue
        if item.name == target.name:
            found += 1
        elif group and re.fullmatch(
                re.escape(target.stem[:group.start()]) + r"(?:\d+|#+|%0\d+d|\[\d+-\d+\])"
                + re.escape(target.suffix), item.name):
            raise ValueError(f"Existing matte has ambiguous or conflicting range for {target}")
    require(found <= 1, f"Duplicate matte registrations for {target}")
    return found == 1


def identity(delivery, current):
    for key in ("version", "project_id", "timeline_id", "timeline_first"):
        require(type(delivery.get(key)) is type(current[key]) and delivery[key] == current[key],
                f"Stale delivery or wrong {key}")
    require(same_rate(delivery.get("fps"), current["fps"]), "Timeline rate changed")


def matching_shot(saved, actual):
    require(actual, f"Missing, unsupported or disabled shot {saved.get('id')}")
    for key in ("id", "media_id", "pool_item_id", "source", "first", "last", "source_first",
                "source_last", "record_first", "record_last", "track", "width", "height",
                "source_stamp"):
        require(type(saved.get(key)) is type(actual[key]) and saved[key] == actual[key],
                f"Shot {actual['id']} changed or lacks {key}")
    require(same_rate(saved.get("fps"), actual["fps"]), "Source rate changed")


def live_media(resolve, before, row):
    """Revalidate a cut after disk preflight, immediately before adding it."""
    project, timeline = active(resolve)
    require(uid(project) == before["project_id"] and uid(timeline) == before["timeline_id"],
            "Project or timeline changed during link")
    fps = rate(timeline.GetSetting("timelineFrameRate") or project.GetSetting("timelineFrameRate"))
    require(same_rate(fps, before["fps"]) and timeline.GetStartFrame() == before["timeline_first"],
            "Timeline timebase changed during link")
    track = row["track"]
    items = rows(timeline.GetItemListInTrack("video", track), "video clips")
    matches = [it for it in items if it.GetUniqueId() == row["id"]]
    require(len(matches) == 1, "Clip moved or disappeared during link")
    current, media = shot(matches[0], track, fps, timeline.GetIsTrackEnabled("video", track))
    matching_shot(row, current)
    return media


def link(resolve, delivery, mode="clip", selection="master", apply=False,
         accept_manual_alignment=False):
    require(mode in ("clip", "timeline"), "Choose clip or timeline mode")
    require(selection in ("master", "packs", "all"), "Choose master, packs or all")
    require(type(apply) is bool and type(accept_manual_alignment) is bool, "Use boolean flags")
    path = Path(text(delivery, "delivery manifest"))
    root = os.getenv("ROTOISFUN_ROOT")
    path = under(path, Path(root).resolve(strict=True)) if root else path.resolve(strict=True)
    require(path.is_file() and path.stat().st_size <= 64 * 1024 * 1024, "Invalid delivery manifest")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    current, pool, refs = scan(resolve)
    identity(manifest, current)
    shots = manifest.get("shots")
    require(isinstance(shots, list) and shots, "No shots in delivery")
    storage = resolve.GetMediaStorage()
    target = uid(pool.GetCurrentFolder()) if mode == "timeline" else None
    by_id = {s["id"]: s for s in current["shots"]}
    reuse = Counter(s["media_id"] for s in current["shots"])
    used, seen, actions = set(), set(), []
    warnings = ["Verify first, middle and last frames in the Color page. "
                "Registration does not create nodes or set sync offsets."]
    for saved in shots:
        item = text(saved.get("id"), "shot ID")
        require(item not in seen, "Duplicate delivered shot ID")
        seen.add(item)
        row = by_id.get(item)
        matching_shot(saved, row)
        names = set()
        chosen = []
        for matte in saved.get("mattes", []):
            name = text(matte.get("name"), "matte name")
            require(name not in names and (name == "master" or re.fullmatch(r"pack\d+", name)),
                    "Duplicate or unknown matte name")
            names.add(name)
            if selection == "all" or (selection == "master") == (name == "master"):
                chosen.append(matte)
        require(chosen and (selection == "packs" or "master" in names),
                f"Shot {item} has no requested matte carriers")
        for matte in chosen:
            media_path = carrier(matte, saved, path.parent, storage)
            require(media_path not in used, "Duplicate matte sequence in delivery")
            used.add(media_path)
            present = registered(pool, refs[item], mode, media_path)
            partial = (matte["first"], matte["last"]) != (row["source_first"], row["source_last"])
            manual = mode == "timeline" or partial or reuse[row["media_id"]] > 1
            if reuse[row["media_id"]] > 1 and mode == "clip":
                warnings.append(f"Shot {item} references a shared media pool source. "
                                "The clip matte will be visible on other uses.")
            actions.append(dict(shot=item, name=matte["name"], path=media_path,
                                first=matte["first"], last=matte["last"],
                                record_first=row["record_first"],
                                source_offset=row["first"] - row["source_first"],
                                timeline_offset=row["record_first"] - current["timeline_first"],
                                matte_offset=row["first"] - matte["first"],
                                manual_alignment=manual, status="existing" if present else "pending"))

    pending = [a for a in actions if a["status"] == "pending"]
    alignment = any(a["manual_alignment"] for a in pending)
    if alignment:
        warnings.append("Timeline, shared or trimmed mattes require a manual sync review. "
                        "Compare the first used source frame with its record position.")
    ready = not alignment or accept_manual_alignment
    result = dict(ready=ready, mode=mode, selection=selection, apply=apply, actions=actions,
                  pending=len(pending), existing=len(actions) - len(pending), added=0,
                  requires_manual_alignment=alignment, manual_alignment_accepted=accept_manual_alignment,
                  folder_id=target, warnings=warnings, status="preflight")
    if not apply:
        return result
    require(ready, "Inspect preflight and explicitly accept manual alignment before linking")
    for action in pending:
        item, filename = action["shot"], action["path"]
        try:
            media = live_media(resolve, current, by_id[item])
            if target:
                require(uid(pool.GetCurrentFolder()) == target, "Current media bin changed")
            if registered(pool, media, mode, filename):
                action["status"] = "existing"
                result["existing"] += 1
            else:
                if mode == "clip":
                    require(storage.AddClipMattesToMediaPool(media, [filename]) is True,
                            "Resolve did not confirm the clip matte")
                else:
                    created = rows(storage.AddTimelineMattesToMediaPool([filename]), "new timeline items")
                    require(len(created) == 1, "Resolve did not create one timeline matte")
                require(registered(pool, media, mode, filename), "Matte registration readback failed")
                action["status"] = "added"
                result["added"] += 1
            result["pending"] -= 1
        except Exception as exc:
            raise RuntimeError(f"Stopped at {filename} after {result['added']} verified additions. "
                               f"Inspect the Media Pool before retrying. No rollback attempted. {exc}") from exc
    result["status"] = "verified"
    return result


def connect():
    session = globals().get("resolve")
    if session is None and globals().get("bmd") is not None:
        session = bmd.scriptapp("Resolve")
    if session is None:
        base = os.getenv("RESOLVE_SCRIPT_API")
        if not base:
            if sys.platform == "darwin":
                base = "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting"
            elif sys.platform == "win32":
                base = Path(os.environ["PROGRAMDATA"]) / "Blackmagic Design/DaVinci Resolve/Support/Developer/Scripting"
            else:
                base = "/opt/resolve/Developer/Scripting"
        sys.path.insert(0, str(Path(base) / "Modules"))
        try:
            import DaVinciResolveScript
        finally:
            sys.path.pop(0)
        session = DaVinciResolveScript.scriptapp("Resolve")
    require(session, "Start Resolve and check local scripting access")
    return session


def run(request, resolve=None):
    """Accept one trusted operator request, never read instructions from delivery.json."""
    require(isinstance(request, dict), "Expected a JSON request")
    options = dict(request)
    action = options.pop("action", None)
    if action == "inventory":
        require(not options, "Inventory does not take extra fields")
        return inventory(resolve if resolve is not None else connect())
    require(action == "link", "Expected action inventory or link")
    return link(resolve if resolve is not None else connect(), **options)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--stdio", action="store_true", help="Read one JSON request from stdin")
    source.add_argument("--inventory", type=Path, help="Write a new inventory JSON file")
    source.add_argument("--delivery", type=Path, help="Check a delivery JSON file")
    parser.add_argument("--mode", choices=["clip", "timeline"], default="clip")
    parser.add_argument("--selection", choices=["master", "packs", "all"], default="master")
    parser.add_argument("--apply", action="store_true", help="Actually register pending matte references")
    parser.add_argument("--accept-manual-alignment", action="store_true")
    args = parser.parse_args(argv)
    if args.stdio:
        result = run(json.load(sys.stdin))
    elif args.delivery:
        result = run(dict(action="link", delivery=str(args.delivery), mode=args.mode,
                          selection=args.selection, apply=args.apply,
                          accept_manual_alignment=args.accept_manual_alignment))
    else:
        require(not args.apply and not args.accept_manual_alignment, "Link flags need a delivery")
        result = run({"action": "inventory"})
    if args.inventory:
        with args.inventory.open("x", encoding="utf-8") as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write("\n")
    else:
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Resolve grade bridge: {error}", file=sys.stderr)
        raise SystemExit(1)
