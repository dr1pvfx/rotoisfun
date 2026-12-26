#!/usr/bin/env python3
"""Check one build via CLI and stdio MCP. Only --probe runs an additional model."""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def plate():
    """One synthetic 512x512 RGB PNG with a centered 256x256 red square."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    green = b"\x00\xff\x00" * 128
    red = b"\xff\x00\x00" * 256
    outer = (b"\x00" + green * 4) * 128
    inner = (b"\x00" + green + red + green) * 256
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 512, 512, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(outer + inner + outer)) + chunk(b"IEND", b""))


def check(args, root):
    executable = shutil.which(args.bin)
    require(executable, f"Executable not found: {args.bin}")
    command = [str(Path(executable).resolve())]
    if args.backends:
        command += ["--backends", str(Path(args.backends).resolve(strict=True))]
    for entry in args.register:
        name, sep, path = entry.partition("=")
        require(name and sep and path, "Expected --register NAME=PATH")
        command += ["--register", f"{name}={Path(path).resolve(strict=True)}"]

    def cli(*argv):
        process = subprocess.run(command + list(argv), cwd=root, stdout=subprocess.PIPE,
                                 check=True, timeout=30)
        return json.loads(process.stdout)

    available = cli("models")["available"]
    for name in ["chroma", *args.expect] + ([args.probe] if args.probe else []):
        require(name in available, f"Missing registration: {name}")
    (root / "square.png").write_bytes(plate())
    project = "smoke.roto"
    shot = cli("init", project, "--source", "square.png", "--first", "1001")
    require((shot["width"], shot["height"], shot["last"]) == (512, 512, 1001),
            "CLI did not create the expected one-frame project")

    with subprocess.Popen(command + ["mcp", "--root", str(root)], cwd=root, text=True,
                          encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        watchdog = threading.Timer(args.timeout, proc.kill)
        watchdog.start()
        request_id = 0

        def rpc(method, params, notify=False):
            nonlocal request_id
            msg = {"jsonrpc": "2.0", "method": method, "params": params}
            if not notify:
                request_id += 1
                msg["id"] = request_id
            print(json.dumps(msg), file=proc.stdin, flush=True)
            if notify:
                return
            line = proc.stdout.readline()
            require(line, f"MCP stopped or timed out during {method}")
            response = json.loads(line)
            require(response.get("id") == request_id and "result" in response,
                    f"Unexpected response to {method}")
            return response["result"]

        def call(name, **arguments):
            result = rpc("tools/call", {"name": name, "arguments": arguments})
            if result.get("isError"):
                detail = result.get("structuredContent", {}).get("error", "tool error")
                raise RuntimeError(f"MCP {name} failed: {detail}")
            return result["structuredContent"]

        try:
            hello = rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                       "clientInfo": {"name": "rotoisfun-smoke", "version": "1"}})
            rpc("notifications/initialized", {}, notify=True)
            tools = {t["name"] for t in rpc("tools/list", {})["tools"]}
            require({"models", "assess", "assess_page", "plan", "assist", "refine", "matte_check", "render",
                     "solve", "submit_solve", "solve_status", "evidence", "review_gif"} <= tools,
                    "MCP server is missing required tools")
            require(set(call("models")["available"]) == set(available),
                    "CLI and MCP registrations differ")
            scan = call("assess", project=project, output="review")
            require(scan["frames_scanned"] == 1 and scan["backing_candidates"] == {"green": 1},
                    "MCP missed the green backing")
            page = rpc("tools/call", {"name": "assess_page",
                        "arguments": {"assessment": "review", "page": 1}})
            require(page["structuredContent"]["frames"][0]["frame"] == 1001 and
                    any(block.get("mimeType") == "image/png" for block in page["content"]),
                    "MCP assessment page did not include frame 1001 and its image")
            labels = {"targets": {"square": [{"first": 1001, "last": 1001, "subject": "rigid",
                       "screen": "green", "difficulty": "easy", "note": "Red square on solid green"}]}}
            plan = call("plan", project=project, assessment="review", labels=labels, output="plan.json")
            decision = plan["intervals"][0]["tools"]
            keyer = "corridorkey2" if "corridorkey2" in available else "chroma"
            require(decision["method"] == "manual_keys" and decision["key"]["helper"] == keyer,
                    "Unexpected synthetic shot plan")
            require(json.loads((root / "plan.json").read_text()) == plan, "Saved plan differs")
            for section in ("solve", "evidence", "review-gif"):
                require(len(call("guide", section=section)["markdown"]) > 300, "Missing " + section)
            job = dict(project=project, plan="plan.json", revision=shot["revision"],
                       target="square", output="planned")
            require(call("solve", **job, dry_run=True)["selector"] == "chroma",
                    "Native solve must stay offline when no helper is requested")
            ticket = call("submit_solve", **job)
            while True:
                status = call("solve_status", job=ticket["job"])
                if status["state"] != "running":
                    break
                time.sleep(0.1)
            require(status["state"] == "completed", status.get("error", "No completed job"))
            review = status["result"]["solve"]
            require(review["profile"] == "green" and review["evidence"]["changed"] == 0,
                    "Unexpected changes on the still")
            evidence = call("evidence", project=review["candidate"], reference=review["before"])
            require(evidence["summary"]["checked_windows"] == 0, "One still has no motion windows")
            gif = call("review_gif", project=review["candidate"], reference=review["before"],
                       output="demo.gif", crop=[100, 100, 80, 80], zoom=3, gain=10)
            require(gif["frames"] == 1 and not gif["plate"] and
                    (root / "demo.gif").read_bytes().startswith(b"GIF"), "Bad local review GIF")
            verified = call("render", project=review["candidate"], output="verified", verify=True)
            require(verified["verified_files"] == 1, "Missing PNG verification")
            result = call("assist", project=project, revision=shot["revision"],
                          helper="chroma", id="square", channel="square")
            stats = call("matte_check", project=project, channel="square")
            area = stats["channels"]["square"]["frames"][0]["spatial"]["area"]
            require(area == 256 * 256, f"Unexpected synthetic matte area: {area}")
            bake = call("refine", project=project, revision=result["revision"], base="square",
                        output="bake", recipe={"passes": [{"mode": "native", "band": {"overlay": 0.65}}]})
            stage = bake["passes"][0]
            require(stage["unknown_pixels"] > 0 and stage["weak_guide_count"] == stage["fallback_count"] == 0,
                    "Unexpected synthetic trimap or native edge fallback")
            overlay = root / "bake" / stage["overlay_project"]
            require(overlay.is_file(), "Missing trimap overlay project")
            baked = call("matte_check", project="bake/refined.roto", channel="final")
            final_area = baked["channels"]["final"]["frames"][0]["spatial"]["area"]
            require(abs(final_area - area) <= 1, f"Native edge fit changed the square area to {final_area}")
            report = {"binary": command[0], "protocol": hello["protocolVersion"],
                      "available": available, "planned_keyer": keyer, "chroma_pixels": area,
                      "background_solve": status["state"], "verified_files": verified["verified_files"],
                      "gif_frames": gif["frames"],
                      "refined_pixels": final_area, "probe": None}
            if args.probe:
                result = call("assist", project=project, revision=result["revision"],
                              helper=args.probe, options=args.options, id="probe", channel="probe")
                probe = call("matte_check", project=project, channel="probe", compare="square")
                frame = probe["channels"]["probe"]["frames"][0]
                values = frame["spatial"]
                report["probe"] = {"name": args.probe, "area": values["area"],
                                   "fractional_pixels": values["fractional_pixels"],
                                   "empty_or_full": values["area"] in (0, 512 * 512)}
                if args.expect_square:
                    require(frame["comparison"]["max_error"] == 0,
                            "Probe output does not match the red square pixel-for-pixel")
                    report["probe"]["exact_square"] = True
            splits = call("render", project=project, output="render", format="png-splits", verify=True)
            require(splits["verified_files"] == 1 + len(result["channels"]), "Unverified splits")
            for channel in result["channels"] + ["alpha"]:
                png = (root / "render" / channel / "matte.1001.png").read_bytes()
                require(png[16:26] == struct.pack(">IIBB", 512, 512, 16, 0),
                        f"Unexpected output format for {channel}")
            proc.stdin.close()
            require(proc.wait(timeout=10) == 0, "MCP did not shut down cleanly")
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                proc.kill()
    saved = cli("inspect", project)
    require(saved["revision"] == result["revision"] and saved["rasters"] == result["rasters"],
            "CLI could not read back the MCP edits")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", default=os.environ.get("ROTOISFUN_BIN", "rotoisfun"))
    parser.add_argument("--backends", metavar="FILE")
    parser.add_argument("--register", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--expect", action="append", default=[], metavar="NAME",
                        help="Require a registered name without invoking it")
    parser.add_argument("--probe", metavar="NAME",
                        help="Run this helper once on synthetic pixels. Can upload or incur costs.")
    parser.add_argument("--expect-square", action="store_true",
                        help="Require --probe to reproduce the red square, as in comfy-smoke")
    parser.add_argument("--options", type=json.loads, default={}, help="JSON object for --probe")
    parser.add_argument("--timeout", type=int, default=180, help="MCP session timeout in seconds")
    args = parser.parse_args()
    if args.timeout <= 0 or not isinstance(args.options, dict):
        parser.error("Use a positive timeout and supply options as a JSON object")
    if (args.options or args.expect_square) and not args.probe:
        parser.error("--options and --expect-square require --probe")
    try:
        with tempfile.TemporaryDirectory(prefix="rotoisfun-smoke-") as directory:
            print(json.dumps(check(args, Path(directory).resolve())))
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as error:
        sys.exit(f"Smoke check failed: {error}")


if __name__ == "__main__":
    main()
