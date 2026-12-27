// Optional browser smoke test. See docs/workspace.md.
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { test } from "node:test";

const { chromium } = createRequire(import.meta.url)("playwright");
const binary = process.env.ROTOISFUN_BIN || "target/debug/rotoisfun";

test("edit animated splines, save and protect concurrent revisions", { timeout: 30000 }, async t => {
  const dir = mkdtempSync(join(tmpdir(), "rotoisfun-ui-"));
  const file = join(dir, "test.roto");
  const read = () => JSON.parse(readFileSync(file, "utf8"));
  execFileSync(binary, [
    "init",
    file,
    "--first",
    "1001",
    "--last",
    "1010",
    "--width",
    "640",
    "--height",
    "360",
  ]);
  const server = spawn(binary, ["serve", file]);
  t.after(() => {
    server.kill();
    rmSync(dir, { recursive: true, force: true });
  });
  const lines = createInterface({ input: server.stdout });
  const { value: url } = await lines[Symbol.asyncIterator]().next();
  const browser = await chromium.launch({ executablePath: process.env.CHROME_BIN });
  t.after(() => browser.close());
  const errors = [];
  async function open(width) {
    const page = await browser.newPage({ viewport: { width, height: 800 } });
    page.on("pageerror", e => errors.push(e.message));
    await page.goto(url);
    await page.locator("#revision:not(:empty)").waitFor();
    assert.equal(await page.evaluate(() => document.body.scrollWidth <= innerWidth), true);
    return page;
  }
  const main = await open(1200);
  const stale = await open(390);
  assert.equal(await main.locator("#hdri").isDisabled(), true);
  const tap = key => main.keyboard.press(key);
  const canvas = main.locator("#canvas");
  const { x, y, width, height } = await canvas.boundingBox();
  const px = (a, b) => [x + width * a, y + height * b];
  await main.locator('[data-tool="pen"]').click();
  await main.mouse.click(...px(0.3, 0.3));
  await main.mouse.move(...px(0.7, 0.3));
  await main.mouse.down();
  await main.mouse.move(...px(0.75, 0.35));
  await main.mouse.up();
  await main.mouse.click(...px(0.6, 0.7));
  await tap("Enter");
  await tap("ArrowRight");
  await main.mouse.move(...px(0.3, 0.3));
  await main.mouse.down();
  await main.mouse.move(...px(0.4, 0.4));
  await main.mouse.up();
  await tap("Control+z");
  await tap("Control+Shift+z");
  await main.locator("#channel").fill("subject");
  await tap("Enter");
  await main.locator("#save").click();
  await main.locator("#dirty").waitFor({ state: "hidden" });
  const {
    shapes: [shape],
  } = read();
  assert.equal(shape.channel, "subject");
  assert.deepEqual(Object.keys(shape.keys), ["1001", "1002"]);
  const a = shape.keys[1001].points,
    b = shape.keys[1002].points;
  assert.equal(a.length, 3);
  assert.notDeepEqual(a[1].o, [0, 0]);
  assert.ok(a[0].p[0] < b[0].p[0]);
  assert.deepEqual(a[1], b[1]);
  const rendered = main.waitForResponse(r => r.url().includes("/matte/1002"));
  await tap("3");
  assert.equal((await rendered).status(), 200);
  const split = main.waitForResponse(r => r.url().includes("channel=subject"));
  await main.locator("#plane").selectOption("subject");
  assert.equal((await split).status(), 200);
  const review = main.locator("#review");
  assert.equal(await review.inputValue(), "");
  for (const view of ["edges", "density", "inverse", "black", "white", "gray", "checker", "split"]) {
    const request = main.waitForResponse(r => new URL(r.url()).searchParams.get("view") === view);
    await review.selectOption(view);
    const response = await request;
    assert.equal(response.status(), 200);
    assert.equal(new URL(response.url()).searchParams.get("channel"), "subject");
    const png = join(dir, view + ".png");
    execFileSync(binary, [
      "preview", file, "--channel", "subject", "--frame", "1002", "--view", view, "--output", png,
    ]);
    assert.ok((await response.body()).equals(readFileSync(png)), view + " must match native preview");
  }
  await tap("3");
  assert.equal(await review.inputValue(), "");
  assert.equal(await main.locator("#plane").inputValue(), "subject");
  assert.equal((await main.request.get(url + "matte/1002?view=unknown")).status(), 400);
  assert.equal((await main.request.get(url + "matte/1002?view=edges&rev=0")).status(), 409);
  await stale.locator('[data-tool="pen"]').click();
  for (const [x, y] of [
    [120, 200],
    [230, 200],
    [160, 290],
  ])
    await stale.locator("#canvas").click({ position: { x, y } });
  await stale.keyboard.press("Enter");
  await stale.locator("#review").selectOption("density");
  assert.match(await stale.locator("#viewerState").textContent(), /Vector draft/);
  assert.equal(await stale.evaluate(() => document.body.scrollWidth <= innerWidth), true);
  await stale.locator("#save").click();
  await stale.locator("dialog[open]").waitFor();
  assert.match(await stale.locator("#modalHeading").textContent(), /changed/);
  assert.deepEqual(read().shapes, [shape]);
  assert.deepEqual(errors, []);
});

test("generate an HDRI and roto assessment while editing", {
  timeout: 60000,
  skip: !process.env.ROTOISFUN_TEST_HDRI && "set ROTOISFUN_TEST_HDRI=1 with the HDRI worker installed",
}, async t => {
  const dir = mkdtempSync(join(tmpdir(), "rotoisfun-hdri-ui-"));
  const file = join(dir, "panorama.roto");
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  // Three untagged 2:1, 24-bit BMPs with different exposure levels.
  const bmp = Buffer.alloc(54 + 256 * 128 * 3);
  bmp.write("BM");
  for (const [offset, value] of [[2, bmp.length], [10, 54], [14, 40], [18, 256], [22, 128]])
    bmp.writeUInt32LE(value, offset);
  bmp.writeUInt16LE(1, 26);
  bmp.writeUInt16LE(24, 28);
  for (const [i, level] of [69, 96, 133].entries())
    writeFileSync(join(dir, `sky.${1001 + i}.bmp`), bmp.fill(level, 54));
  execFileSync(binary, ["init", file, "--source", join(dir, "sky.####.bmp"), "--first", "1001"]);
  const server = spawn(binary, ["serve", file]);
  t.after(() => server.kill());
  const { value: url } = await createInterface({ input: server.stdout })[Symbol.asyncIterator]().next();
  const browser = await chromium.launch({ executablePath: process.env.CHROME_BIN });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1200, height: 800 } });
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.goto(url);
  const click = id => page.locator("#" + id).click();
  const post = data => page.request.post(url + "hdri", { data });
  const settings = { revision: 0, first: 1001, last: 1003, width: 512,
    projection: "latlong", alignment: "fixed", fill: "diffuse", exposures: [-1, 0, 1], assess: true };
  assert.equal((await post({ ...settings, output: dir })).status(), 400);
  assert.equal((await post({ ...settings, matchmove: dir })).status(), 400);
  assert.match(await (await post({ ...settings, alignment: "matchmove" })).text(), /--matchmove/);
  assert.equal((await post({ ...settings, revision: 1 })).status(), 409);
  assert.equal((await post(JSON.stringify(settings))).status(), 400);
  assert.match(await (await post({ ...settings, holdout: "x".repeat(8192) })).text(), /too large/);

  await click("hdri");
  assert.equal(await page.locator("#hdriMatchmove").count(), 0);
  await click("hdriCurrent");
  assert.equal(await page.locator("#hdriLast").inputValue(), "1001");
  assert.equal(await page.locator("#hdriBracket").isHidden(), true);
  await click("hdriAll");
  await page.locator("#hdriProjection").selectOption("latlong");
  assert.equal(await page.locator("#hdriFov").isHidden(), true);
  await page.locator("#hdriWidth").selectOption("512");
  await page.locator("#hdriAssess").check();
  const highlights = page.locator("#hdriHighlights");
  assert.equal(await highlights.inputValue(), "");
  await highlights.selectOption("diffhdr");
  assert.equal(await page.locator("#hdriWidth").inputValue(), "2048");
  assert.equal(await page.locator("#hdriWidth").isDisabled(), true);
  await page.locator("#hdriExposures").fill("0, +1");
  assert.equal(await page.locator("#hdriWidth").inputValue(), "512");
  await click("hdriSubmit");
  assert.match(await page.locator("#hdriError").textContent(), /Enter 3/);
  await page.locator("#hdriExposures").fill("−1, 0, +1");
  assert.equal(await page.locator("#hdriHighlights").isDisabled(), true);

  // Delay the response so even very fast machines exercise the running state.
  let release;
  const ready = new Promise(resolve => (release = resolve));
  await page.route(url + "hdri", async route => {
    const response = await route.fetch();
    await ready;
    await route.fulfill({ response });
  });
  const sent = page.waitForRequest(url + "hdri");
  await click("hdriSubmit");
  assert.deepEqual((await sent).postDataJSON(), settings);
  await click("hdri");
  await click("hdriDismiss");
  await click("next");
  assert.equal(await page.locator("#frame").inputValue(), "1002");
  const response = page.waitForResponse(url + "hdri");
  release();
  const result = await (await response).json();
  assert.ok(result.output, result.error);
  assert.equal(result.coverage, 1);
  await page.locator("#hdri.ready").click();
  await page.locator("#hdriPreview").evaluate(img => img.decode());
  await click("hdriLighting");
  await page.locator("#hdriSpheres").evaluate(img => img.decode());
  assert.equal(await page.locator("#hdriEstimates").isHidden(), true);
  await click("hdriObserved");
  await page.locator("#hdriMask").evaluate(img => img.decode());
  assert.equal(await page.locator("#hdriPreview").isHidden(), true);
  await click("hdriImage");
  const map = await page.locator("#hdriPath").textContent();
  assert.equal(map, join(result.output, "environment.exr"));
  assert.equal(readFileSync(map).readUInt32LE(0), 20000630);
  assert.equal(await page.locator("#hdriAssessment").isVisible(), true);
  const index = JSON.parse(readFileSync(join(result.output, "assessment", "assessment.json")));
  assert.equal(index.last, 1003);

  // Prepare an SDR panorama for another machine, without running a model.
  await page.unroute(url + "hdri");
  await click("hdriConfigure");
  await click("hdriCurrent");
  await highlights.selectOption("prepare");
  await page.locator("#hdriAssess").uncheck();
  const prepared = page.waitForResponse(url + "hdri");
  await click("hdriSubmit");
  const panorama = await (await prepared).json();
  assert.equal(panorama.diffhdr_input, "diffhdr.png", panorama.error);
  assert.equal(panorama.width, 2048);
  await page.locator("#hdri.ready").click();
  const path = page.locator("#hdriPath");
  assert.equal(await path.textContent(), join(panorama.output, "diffhdr.png"));
  assert.equal(readFileSync(await path.textContent()).readUInt32BE(16), 2048);
  await page.locator("#hdriFile").selectOption("exr");
  assert.equal(await path.textContent(), join(panorama.output, "environment.exr"));
  await click("hdriClose");
  await page.setViewportSize({ width: 390, height: 800 });
  await page.locator('[data-tool="pen"]').click();
  await page.locator("#canvas").click({ position: { x: 130, y: 180 } });
  await click("hdri");
  await click("hdriConfigure");
  assert.equal(await page.locator("#hdriSubmit").isDisabled(), true);
  assert.equal(await page.locator("#hdriDialog").evaluate(el => el.scrollWidth <= el.clientWidth), true);

  // The solve can only be chosen by the local launcher. Map project frame
  // 1001 to camera frame 0, then choose the second frame in the editor.
  execFileSync(process.env.ROTOISFUN_GRADE_PYTHON || "python3", ["-I", "-B", "-c", `
import json, sys, pathlib
import numpy as np
import OpenImageIO as oiio
root = pathlib.Path(sys.argv[1])
gate = dict(width=256, height=128)
(root / "lens.json").write_text(json.dumps(gate))
solve = dict(gate, K=[[128, 0, 127.5], [0, 128, 63.5], [0, 0, 1]], first=0, poses=[np.eye(4).tolist()] * 3)
(root / "solution.json").write_text(json.dumps(solve))
y, x = np.indices((128, 256), dtype=np.float32)
path = str(root / "undistort.exr")
out = oiio.ImageOutput.create(path)
assert out.open(path, oiio.ImageSpec(256, 128, 3, oiio.FLOAT))
assert out.write_image(np.stack([(x + .5) / 256, 1 - (y + .5) / 128, x * 0], axis=2))
assert out.close()
`, dir]);
  const solved = spawn(binary, ["serve", file, "--matchmove", dir, "--camera-first", "0"]);
  t.after(() => solved.kill());
  const { value: launch } = await createInterface({ input: solved.stdout })[Symbol.asyncIterator]().next();
  const active = await browser.newPage();
  await active.goto(launch);
  await active.locator("#revision:not(:empty)").waitFor();
  await active.locator("#next").click();
  await active.locator("#hdri").click();
  const camera = active.locator("#hdriAlignment");
  assert.equal(await camera.inputValue(), "matchmove");
  await camera.selectOption("auto");
  assert.equal(await active.locator("#hdriFov").isVisible(), true);
  await camera.selectOption("matchmove");
  await active.locator("#hdriCurrent").click();
  assert.equal(await camera.isVisible(), true);
  assert.equal(await active.locator("#hdriFov").isHidden(), true);
  await active.locator("#hdriWidth").selectOption("512");
  const rendered = active.waitForResponse(launch + "hdri");
  await active.locator("#hdriSubmit").click();
  const solvedResponse = await rendered;
  const params = solvedResponse.request().postDataJSON();
  assert.equal(params.sdr_expansion, undefined);
  assert.equal(params.highlight_stops, undefined);
  const report = await solvedResponse.json();
  assert.equal(report.alignment, "matchmove", report.error);
  assert.equal(report.camera.camera_first, 1);
  assert.equal(report.camera.camera_last, 1);
  await active.locator("#hdri.ready").click();
  assert.match(await active.locator("#hdriKind").textContent(), /Matchmove solve/);
  assert.deepEqual(errors, []);
});
