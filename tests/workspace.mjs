// Optional browser smoke test. See docs/workspace.md.
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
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
