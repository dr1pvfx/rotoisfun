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


def png(value, width=8, height=6, alpha=False):
    """Make a 16-bit grayscale or RGBA PNG with the standard library."""
    def chunk(name, data):
        return (struct.pack(">I", len(data)) + name + data
                + struct.pack(">I", zlib.crc32(name + data)))

    header = struct.pack(">IIBBBBB", width, height, 16, 6 if alpha else 0, 0, 0, 0)
    sample = struct.pack(">4H", 65535, 65535, 65535, value) if alpha else struct.pack(">H", value)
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
