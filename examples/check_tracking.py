"""Measure tracked landmark error against a densely keyed reference via stdio MCP.

Run with --help. The original project stays untouched. The output project
contains just the selected group, including the seed poses and generated keys.
"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time


def measure(args, call):
    project = json.loads(args.reference.read_text(encoding="utf-8"))
    keep = sorted(set(args.keep))
    first, last = project["first"], project["last"]
    if len(keep) < 2 or keep[0] != first or keep[-1] != last or last - first > 512:
        raise ValueError("Include both project endpoints. Use at most 512 intervals.")
    if not project.get("source"):
        raise ValueError("The reference needs a plate")
    selected = [s for s in project["shapes"] if s.get("enabled", True)
                and (args.group or s["id"] == args.id)]
    ids = [s["id"] for s in selected]
    if args.id not in ids:
        raise ValueError("Choose an enabled primary spline")
    holdout = sorted(set(range(first, last + 1)) - set(keep))
    if not holdout:
        raise ValueError("Leave at least one frame out for evaluation")
    edits = []
    for shape in selected:
        if any(str(f) not in shape["keys"] for f in range(first, last + 1)):
            raise ValueError(f"{shape['id']} needs a reference key on every frame")
        anchors = {str(f): shape["keys"][str(f)] for f in keep}
        edits.append({"op": "put", "shape": dict(shape, keys=anchors)})

    # Only the retained poses and the original plate reach the tracker.
    dest = args.output.name
    created = call("init", project=dest, source=project["source"], first=first,
                   last=last, fps=project["fps"], brief=project.get("brief", ""))
    seeded = call("apply", project=dest, revision=created["revision"], edits=edits)
    request = dict(project=dest, revision=seeded["revision"], id=args.id,
                   also=[name for name in ids if name != args.id],
                   method=args.method, backend=args.backend, search=args.search,
                   bidirectional=True, detail=True, **{"from": first, "to": last})
    start = time.perf_counter()
    report = call("track", **request)
    elapsed = time.perf_counter() - start
    if report["stopped"] or report["written"] != len(holdout) * len(ids):
        raise RuntimeError(f"Incomplete solve. See {report['stopped']}")
    tracked = call("inspect", project=dest, full=True)
    by_id = {s["id"]: s["keys"] for s in tracked["shapes"]}
    errors = []
    for shape in selected:
        result = by_id[shape["id"]]
        for f in holdout:
            actual = result[str(f)]["points"]
            reference = shape["keys"][str(f)]["points"]
            errors.extend(math.dist(a["p"], b["p"]) for a, b in zip(actual, reference, strict=True))
    errors.sort()
    return dict(seed_frames=keep, held_out_frames=len(holdout), landmarks=len(errors),
                median_px=statistics.median(errors), p90_px=errors[math.ceil(0.9*len(errors))-1],
                max_px=max(errors), track_roundtrip_seconds=elapsed, request=request, report=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path, help="new .roto beside the reference")
    parser.add_argument("--keep", nargs="+", required=True, type=int, help="frames to retain")
    parser.add_argument("--id", required=True, help="primary shape")
    parser.add_argument("--group", action="store_true", help="link all enabled splines")
    parser.add_argument("--backend", default="lk", choices=["lk", "patch"])
    parser.add_argument("--method", default="flow", choices=["flow", "auto", "similarity", "affine", "planar"])
    parser.add_argument("--search", type=int, default=32)
    args = parser.parse_args()
    root = args.reference.resolve().parent
    if args.output.parent.resolve() != root or args.output.exists() or args.output.is_symlink():
        parser.error("Choose a fresh output project beside the reference")
    exe = os.environ.get("ROTOISFUN_BIN", "rotoisfun")
    with subprocess.Popen([exe, "mcp", "--root", str(root)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, encoding="utf-8") as server:
        sequence = 0

        def rpc(method, params, notify=False):
            nonlocal sequence
            sequence += 1
            msg = dict(jsonrpc="2.0", method=method, params=params)
            if not notify:
                msg["id"] = sequence
            print(json.dumps(msg), file=server.stdin, flush=True)
            if not notify:
                for line in server.stdout:
                    reply = json.loads(line)
                    if reply.get("id") == sequence:
                        if "error" in reply:
                            raise RuntimeError(reply["error"])
                        return reply["result"]
                raise RuntimeError("Server closed the connection")

        def call(name, **arguments):
            reply = rpc("tools/call", dict(name=name, arguments=arguments))
            if reply.get("isError"):
                raise RuntimeError(reply["content"])
            return reply["structuredContent"]

        rpc("initialize", dict(protocolVersion="2025-06-18", capabilities={},
                               clientInfo=dict(name="measure-tracking", version="1")))
        rpc("notifications/initialized", {}, notify=True)
        print(json.dumps(measure(args, call), indent=2))


if __name__ == "__main__":
    main()
