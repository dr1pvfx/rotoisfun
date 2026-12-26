"""Loopback integration tests for the CLI and the actual stdio MCP server.

The fake provider accepts synthetic PNGs. No model, account, GPU or network
outside the test process and the local rotoisfun binary is needed.
"""

import base64
from contextlib import contextmanager
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import threading
import unittest
from urllib.parse import parse_qs, urlsplit
import zlib


ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("ROTOISFUN_BIN", ROOT / "target/debug/rotoisfun")).resolve()
EXAMPLES = ROOT / "examples/backends"
TOKEN = "loopback-test-only-value"
KEY = "RIF_TEST_BACKEND_TOKEN"
MAGIC = b"\x89PNG\r\n\x1a\n"


def png(value, width=8, height=6, alpha=False, bits=16):
    """Make a grayscale or RGBA PNG with the standard library."""
    def chunk(name, data):
        return (struct.pack(">I", len(data)) + name + data
                + struct.pack(">I", zlib.crc32(name + data)))

    header = struct.pack(">IIBBBBB", width, height, bits, 6 if alpha else 0, 0, 0, 0)
    sample = struct.pack(">H" if bits == 16 else ">B", value)
    if alpha:
        sample = b"\xff" * (3 * bits // 8) + sample
    line = b"\0" + sample * width
    return (MAGIC + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(line * height)) + chunk(b"IEND", b""))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, body, status=200, location=None):
        kind = "image/png"
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
            kind = "application/json"
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        if location:
            self.send_header("Location", location)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        srv = self.server
        srv.paths.append(self.path)
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path in [srv.comfy_prefix + "/upload/image", "/v1.0/removebg"]:
            header = "Content-Type: " + self.headers["Content-Type"] + "\r\n\r\n"
            parts = BytesParser(policy=default).parsebytes(header.encode() + body)
            form = {}
            for part in parts.iter_parts():
                field = part.get_param("name", header="Content-Disposition")
                form[field] = part.get_payload(decode=True)
                if field == "image":
                    srv.uploads.append((part.get_filename(), form[field]))
            if self.path == "/v1.0/removebg":
                if self.headers.get("X-Api-Key") != TOKEN or "Authorization" in self.headers:
                    self.reply({}, status=401)
                    return
                srv.requests.append(form)
                self.reply(png(26000, alpha=True))
                return
            self.reply({"name": f"plate {len(srv.uploads)}.png",
                        "subfolder": "upload", "type": "input"})
        elif self.path == srv.comfy_prefix + "/prompt":
            srv.prompts.append(json.loads(body))
            self.reply({"prompt_id": f"job-{len(srv.prompts)}", "number": 0, "node_errors": {}})
        elif self.path == "/predict":
            data = json.loads(body)
            srv.requests.append(data)
            if self.headers.get("Authorization") != "Bearer " + TOKEN or srv.mode == "denied":
                # A misbehaving service might echo a credential in an error.
                self.reply({"error": self.headers.get("Authorization")}, status=401)
            elif srv.mode == "redirect":
                self.reply({}, status=307, location="/unexpected")
            elif srv.mode == "wrong size" and len(srv.requests) == 2:
                self.reply(png(0, width=7))
            elif srv.mode == "oversized":
                # The client should reject the advertised size at the headers.
                self.send_response(200)
                self.send_header("Content-Length", str(2 << 20))
                self.end_headers()
            elif srv.mode == "json":
                self.reply({"prediction": base64.b64encode(png(21000)).decode()})
            else:
                self.reply(png(10000 * len(srv.requests)))
        else:
            self.reply({}, status=404)

    def do_GET(self):
        srv = self.server
        srv.paths.append(self.path)
        route = urlsplit(self.path)
        if route.path.startswith(srv.comfy_prefix + "/history/"):
            job = route.path.split("/")[-1]
            if job not in srv.polled or srv.mode == "pending":
                srv.polled.add(job)
                self.reply({})
                return
            image = {"filename": job + " #1.png", "subfolder": "test mats", "type": "output"}
            images = [image, image] if srv.mode == "batch" else [image]
            status = "error" if srv.mode == "failed" else "success"
            self.reply({job: {"outputs": {srv.output_node: {"images": images}},
                              "status": {"status_str": status, "completed": status == "success"}}})
        elif route.path == srv.comfy_prefix + "/view":
            srv.views.append(parse_qs(route.query))
            self.reply(png(10000 * len(srv.views)))
        else:
            self.reply({}, status=404)


@unittest.skipUnless(BIN.is_file(), "build with cargo build or set ROTOISFUN_BIN")
class BackendTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name).resolve()
        self.shots = base / "shots"
        self.shots.mkdir()
        self.project = self.shots / "shot.roto"
        self.original = json.dumps({
            "version": 1, "revision": 0, "width": 8, "height": 6, "fps": 24,
            "first": 1017, "last": 1018, "source": "plate.####.png",
            "brief": "private brief", "shapes": [], "rasters": [],
        })
        self.project.write_text(self.original)
        for f, gray in [(1017, 11111), (1018, 46000)]:
            (self.shots / f"plate.{f}.png").write_bytes(png(gray))

        srv = self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(srv.server_close)
        srv.paths, srv.prompts, srv.requests, srv.uploads, srv.views = [], [], [], [], []
        srv.polled = set()
        srv.comfy_prefix = "/api"
        srv.mode = "raw"
        srv.output_node = "4"
        worker = threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_port}"
        self.config = base / "config" / "profiles.json"
        shutil.copytree(EXAMPLES, self.config.parent)
        self.profiles = json.loads(self.config.read_text())["profiles"]
        for profile in self.profiles.values():
            profile["url"] = url + urlsplit(profile["url"]).path
        http = json.loads((EXAMPLES / "cloud.json").read_text())["profiles"]["cloud-mask"]
        http.update(url=url + "/predict", token_env=KEY, allow_remote=False)
        self.profiles["cloud-mask"] = http
        form = json.loads((EXAMPLES / "removebg.json").read_text())["profiles"]["removebg"]
        form.update(url=url + "/v1.0/removebg", token_env=KEY, allow_remote=False)
        self.profiles["removebg"] = form
        self.env = {**os.environ, KEY: TOKEN}

    def command(self):
        self.config.write_text(json.dumps({"profiles": self.profiles}))
        return [BIN, "--backends", self.config]

    def cli(self, *args, ok=True):
        result = subprocess.run(self.command() + list(args), cwd=self.shots,
                                env=self.env, capture_output=True, text=True, timeout=15)
        self.assertNotIn(TOKEN, result.stdout + result.stderr)
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        return json.loads(result.stdout if ok else result.stderr)

    def assist(self, name, ok=True, **options):
        return self.cli("assist", "shot.roto", "--revision", "0", "--helper", name,
                        "--id", "Local result", "--channel", "hair",
                        "--options", json.dumps(options), ok=ok)

    @contextmanager
    def mcp(self):
        with subprocess.Popen(self.command() + ["mcp", "--root", self.shots],
                              cwd=self.shots, env=self.env, text=True,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as proc:
            timer = threading.Timer(15, proc.kill)
            timer.start()

            def rpc(method, params, idx):
                message = {"jsonrpc": "2.0", "method": method, "params": params}
                if idx:
                    message["id"] = idx
                print(json.dumps(message), file=proc.stdin, flush=True)
                if idx:
                    line = proc.stdout.readline()
                    self.assertNotIn(TOKEN, line)
                    result = json.loads(line)
                    self.assertEqual(result["id"], idx)
                    return result["result"]

            def tool(idx, name, **args):
                return rpc("tools/call", {"name": name, "arguments": args}, idx)

            try:
                rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                   "clientInfo": {"name": "backend-test", "version": "1"}}, 1)
                rpc("notifications/initialized", {}, 0)
                yield tool
            finally:
                proc.stdin.close()
                proc.wait()
                timer.cancel()
                self.assertNotIn(TOKEN, proc.stderr.read())

    def assert_rolled_back(self):
        self.assertEqual(self.project.read_text(), self.original)
        self.assertFalse(list((self.shots / ".rotoisfun").glob("matte-*")))

    def assert_matte(self, values):
        doc = json.loads(self.project.read_text())
        self.assertEqual(doc["revision"], 1)
        self.assertEqual(len(doc["rasters"]), 1)
        self.assertNotIn(TOKEN, self.project.read_text())
        report = self.cli("matte-check", "shot.roto", "--channel", "hair", "--detail")
        rows = report["channels"]["hair"]["frames"]
        self.assertEqual([r["frame"] for r in rows], [1017, 1018])
        for row, value in zip(rows, values):
            self.assertAlmostEqual(row["spatial"]["area"], 48 * value / 65535, places=4)

    def guide(self, **overrides):
        shot = json.loads(self.original)
        shot["rasters"] = [{"id": "private guide", "channel": "guide",
                            "first": 1017, "last": 1018, "enabled": False,
                            "component": "luma", "source": "guide.####.png", **overrides}]
        self.original = json.dumps(shot)
        self.project.write_text(self.original)
        for frame, value in [(1017, 128), (1018, 255)]:
            (self.shots / f"guide.{frame}.png").write_bytes(png(value, bits=8))

    def check_guides(self, uploads):
        self.assertEqual(len(uploads), 2)
        for data, expected in zip(uploads, [128, 255]):
            self.assertTrue(data.startswith(MAGIC))
            self.assertEqual(data[16:26], struct.pack(">IIBB", 8, 6, 8, 0))
            # First pixel of the top scanline has zero predictor for every PNG filter.
            i = data.index(b"IDAT")
            length = struct.unpack(">I", data[i-4:i])[0]
            self.assertEqual(zlib.decompress(data[i+4:i+4+length])[1], expected)

    def test_comfy_second_load_image_and_mcp_guide(self):
        self.guide()
        profile = self.profiles["comfy-smoke"]
        profile["trimap_node"] = "5"
        path = self.config.parent / profile["workflow"]
        graph = json.loads(path.read_text())
        graph["5"] = {"class_type": "LoadImage", "inputs": {"image": "trimap.png"}}
        graph["2"] = {"class_type": "TestRefiner", "inputs": {
            "image": ["1", 0], "guide": ["5", 0], "channel": "red"}}
        path.write_text(json.dumps(graph))
        with self.mcp() as call:
            models = call(2, "models")["structuredContent"]["backends"]
            self.assertTrue(models["comfy-smoke"]["trimap"])
            self.assertIn("trimap", models["comfy-smoke"]["options"])
            self.assertFalse(models["cloud-mask"].get("trimap"))
            response = call(3, "assist", project="shot.roto", revision=0,
                            helper="comfy-smoke", id="out", channel="hair",
                            options={"trimap": "private guide", "channel": "green"})
            self.assertEqual(response["structuredContent"]["revision"], 1, response)
        self.assertEqual(len(self.server.uploads), 4)
        self.check_guides([data for _, data in self.server.uploads[1::2]])
        for i, record in enumerate(self.server.prompts):
            self.assertNotIn("private guide", json.dumps(record))
            nodes = record["prompt"]
            self.assertEqual(nodes["1"]["inputs"]["image"], f"upload/plate {2*i+1}.png")
            self.assertEqual(nodes["5"]["inputs"]["image"], f"upload/plate {2*i+2}.png")
            self.assertEqual(nodes["2"]["inputs"]["guide"], ["5", 0])

    def test_http_json_and_multipart_guide(self):
        self.guide()
        for name in ("cloud-mask", "removebg"):
            self.project.write_text(self.original)
            self.profiles[name]["trimap_field"] = "guide_png"
            self.server.requests.clear()
            self.assist(name, trimap="private guide")
            guides = []
            for record in self.server.requests:
                self.assertNotIn("trimap", record)
                self.assertNotIn("private guide", str(record))
                content = record["guide_png"]
                guides.append(base64.b64decode(content) if name == "cloud-mask" else content)
            self.check_guides(guides)

    def test_refine_binds_the_generated_trimap_without_transmitting_raster_ids(self):
        self.guide(enabled=True)
        self.profiles["cloud-mask"]["trimap_field"] = "guide_png"
        with self.mcp() as call:
            args = dict(project="shot.roto", base="guide", output="publish")
            for inference in [{"helper": "removebg"},
                              {"helper": "cloud-mask", "options": {"trimap": "private guide"}}]:
                result = call(2, "refine", **args, recipe={
                    "passes": [{"mode": "model", "inference": inference}]})
                self.assertTrue(result["isError"], result)
            self.assertFalse(self.server.paths)
            result = call(3, "refine", **args, recipe={
                "passes": [{"mode": "model", "inference": {"helper": "cloud-mask"}}]})
            self.assertIn("structuredContent", result, result)
        self.check_guides([base64.b64decode(r["guide_png"]) for r in self.server.requests])
        self.assertNotIn("private guide", str(self.server.requests))
        self.assertTrue((self.shots / "publish" / "final" / "matte.1017.png").is_file())
        self.assertEqual(self.original, self.project.read_text())

    def test_guide_preflight_rejects_bad_sequences_before_upload(self):
        self.guide()
        self.assist("cloud-mask", ok=False, trimap="private guide")
        self.profiles["cloud-mask"]["trimap_field"] = "guide"
        for opts in [{}, {"trimap": True}, {"trimap": "../guide.png"}, {"trimap": "Local result"}]:
            self.assist("cloud-mask", ok=False, **opts)
        for overrides in [{"component": "red"}, {"last": 1017}]:
            self.guide(**overrides)
            self.assist("cloud-mask", ok=False, trimap="private guide")
        self.guide()
        for bad in [png(128), png(128, width=7, bits=8), png(128, alpha=True, bits=8),
                    png(127, bits=8), b"bad png"]:
            (self.shots / "guide.1018.png").write_bytes(bad)
            self.assist("cloud-mask", ok=False, trimap="private guide")
        self.assertFalse(self.server.paths)
        self.assert_rolled_back()

    def test_mcp_checks_every_guide_path_before_upload(self):
        self.guide()
        self.profiles["cloud-mask"]["trimap_field"] = "guide"
        source = self.shots / "guide.1018.png"
        outside = self.shots.parent / "outside.png"
        source.rename(outside)
        try:
            source.symlink_to(outside)
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.mcp() as call:
            response = call(2, "assist", project="shot.roto", revision=0, id="out",
                            helper="cloud-mask", options={"trimap": "private guide"})
            self.assertTrue(response["isError"])
            self.assertIn("outside MCP root", str(response))
        self.assertFalse(self.server.paths)
        self.assert_rolled_back()

    def test_trimaps_require_distinct_reserved_slots(self):
        for field in ("", "image", "model", "text", "not a label"):
            self.profiles["bad"] = {**self.profiles["cloud-mask"], "trimap_field": field}
            self.cli("models", ok=False)
        profile = self.profiles["comfy-smoke"]
        for node in ("1", "2", "4", "missing"):
            self.profiles["bad"] = {**profile, "trimap_node": node}
            self.cli("models", ok=False)
        graph = self.config.parent / profile["workflow"]
        nodes = json.loads(graph.read_text())
        nodes["5"] = nodes["1"]
        graph.write_text(json.dumps(nodes))
        for bindings in [{"trimap": ["2", "channel"]}, {"name": ["5", "image"]}]:
            self.profiles["bad"] = {**profile, "trimap_node": "5", "bindings": bindings}
            self.cli("models", ok=False)
        self.assertFalse(self.server.paths)

    def test_comfy_graph_and_history_retrieval(self):
        discovery = self.cli("models")
        self.assertIn("comfy-birefnet", discovery["available"])
        self.assertIn("channel", discovery["backends"]["comfy-smoke"]["options"])
        self.assertFalse(self.server.paths)
        self.assist("comfy-smoke", channel="green")
        self.assert_matte([10000, 20000])
        self.assertEqual(len(self.server.uploads), 2)
        self.assertEqual(len(set(name for name, _ in self.server.uploads)), 2)
        self.assertNotEqual(self.server.uploads[0][1], self.server.uploads[1][1])
        self.assertEqual(len(self.server.views), 2)
        for n, (filename, image) in enumerate(self.server.uploads, 1):
            self.assertTrue(image.startswith(MAGIC))
            self.assertNotIn("plate.", filename)
            record = self.server.prompts[n - 1]
            self.assertNotIn("private brief", json.dumps(record))
            graph = record["prompt"]
            self.assertEqual(graph["1"]["inputs"]["image"], f"upload/plate {n}.png")
            self.assertEqual(graph["2"]["inputs"]["channel"], "green")
            self.assertEqual(graph["4"]["inputs"]["images"], ["3", 0])
            self.assertEqual(self.server.views[n - 1], {
                "filename": [f"job-{n} #1.png"], "type": ["output"], "subfolder": ["test mats"]})

    def test_comfy_routes_preserve_nested_prefix_with_trailing_slash(self):
        prefix = self.server.comfy_prefix = "/studio/comfy/api"
        profile = self.profiles["comfy-smoke"]
        profile["url"] = f"http://127.0.0.1:{self.server.server_port}{prefix}/"
        self.assist("comfy-smoke")
        self.assert_matte([10000, 20000])
        self.assertEqual([urlsplit(path).path for path in self.server.paths], [
            prefix + route
            for job in ("job-1", "job-2")
            for route in ("/upload/image", "/prompt", f"/history/{job}", f"/history/{job}", "/view")
        ])

    def test_mcp_options_revision_guard_and_backend_switch(self):
        with self.mcp() as call:
            models = call(2, "models")["structuredContent"]
            self.assertIn("cloud-mask", models["available"])
            self.assertEqual(models["backends"]["cloud-mask"]["kind"], "http")
            args = {"project": "shot.roto", "revision": 0, "id": "Model pass",
                    "channel": "hair", "helper": "cloud-mask"}
            denied = call(3, "assist", **args, options={"url": "http://127.0.0.1:1"})
            self.assertTrue(denied["isError"])
            self.assertFalse(self.server.paths)
            self.assert_rolled_back()
            result = call(4, "assist", **args, options={"text": "hair"})
            self.assertEqual(result["structuredContent"]["revision"], 1, result)
            wrong_revision = call(5, "assist", **args)
            self.assertTrue(wrong_revision["isError"])
            args["revision"] = 1
            duplicate = call(6, "assist", **args)
            self.assertTrue(duplicate["isError"])
            self.assertEqual(len(self.server.requests), 2)
            self.assert_matte([10000, 20000])
            for data in self.server.requests:
                self.assertEqual(set(data), {"image", "model", "text"})
                self.assertEqual(data["text"], "hair")
                self.assertTrue(base64.b64decode(data["image"], validate=True).startswith(MAGIC))
            self.server.output_node = "5"
            args.update(helper="comfy-birefnet", id="Alternate model", channel="person")
            result = call(7, "assist", **args, options={"resolution": 512})
            self.assertEqual(result["structuredContent"]["revision"], 2, result)
            self.assertEqual(self.server.prompts[0]["prompt"]["3"]["inputs"]["resolution"], 512)

    def test_http_custom_fields_and_json_result(self):
        self.profiles["cloud-mask"].update(image_field="png", mask_field="prediction")
        self.server.mode = "json"
        self.assist("cloud-mask")
        self.assert_matte([21000, 21000])
        self.assertEqual(set(self.server.requests[0]), {"png", "model"})

    def test_multipart_raw_api_key_and_rgba_response(self):
        self.assist("removebg")
        self.assert_matte([26000, 26000])
        self.assertEqual(len(self.server.requests), 2)
        for data in self.server.requests:
            self.assertEqual(set(data), {"image_file", "size", "format"})
            self.assertTrue(data["image_file"].startswith(MAGIC))
            self.assertEqual(data["format"], b"png")
            self.assertEqual(data["size"], b"auto")

    def test_http_errors_do_not_publish_partial_results_or_follow_redirects(self):
        for mode, expected in [("denied", 1), ("redirect", 1), ("wrong size", 2), ("oversized", 1)]:
            with self.subTest(mode=mode):
                self.server.mode = mode
                self.server.paths.clear()
                self.server.requests.clear()
                result = self.assist("cloud-mask", ok=False)
                if mode == "oversized":
                    self.assertIn("byte limit", result["error"])
                self.assertEqual(self.server.paths, ["/predict"] * expected)
                self.assert_rolled_back()

    def test_bad_mask_component_stops_before_paying_for_second_frame(self):
        self.profiles["cloud-mask"]["component"] = "alpha"
        self.assist("cloud-mask", ok=False)
        self.assertEqual(self.server.paths, ["/predict"])
        self.assert_rolled_back()

    def test_comfy_failures_and_timeout_do_not_download_or_commit(self):
        self.profiles["comfy-smoke"]["timeout_seconds"] = 1
        for mode in ["failed", "batch", "pending"]:
            with self.subTest(mode=mode):
                self.server.mode = mode
                self.server.paths.clear()
                self.assist("comfy-smoke", ok=False)
                self.assertIn("/api/prompt", self.server.paths)
                self.assertFalse(self.server.views)
                self.assert_rolled_back()

    def test_missing_auth_and_invalid_options_rejected_before_upload(self):
        self.assist("comfy-smoke", ok=False, channel=["2", 0])
        self.assist("comfy-smoke", ok=False, channel=True)
        self.assist("cloud-mask", ok=False, model="private override")
        self.assist("cloud-mask", ok=False, text={"secret": 1})
        del self.env[KEY]
        self.assist("cloud-mask", ok=False)
        self.assertFalse(self.server.paths)
        self.assert_rolled_back()

    def test_mcp_rejects_out_of_root_plate_before_upload(self):
        source = self.shots / "plate.1017.png"
        source.rename(self.shots.parent / "outside.png")
        try:
            source.symlink_to(self.shots.parent / "outside.png")
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.mcp() as call:
            denied = call(2, "assist", project="shot.roto", revision=0,
                          id="bad", helper="cloud-mask")
            self.assertTrue(denied["isError"])
        self.assertFalse(self.server.paths)
        self.assert_rolled_back()

    def test_unsafe_configuration_rejected_offline(self):
        invalid = [
            {"url": "http://example.invalid", "allow_remote": True},
            {"url": "https://example.invalid", "allow_remote": False},
            {"url": "https://demo:password@example.invalid", "allow_remote": True},
            {"url": "https://example.invalid", "allow_remtoe": True},
            {"options": ["model"]},
        ]
        for change in invalid:
            with self.subTest(change=change):
                self.profiles["bad"] = {**self.profiles["cloud-mask"], **change}
                self.cli("models", ok=False)
        self.assertFalse(self.server.paths)


if __name__ == "__main__":
    unittest.main()
