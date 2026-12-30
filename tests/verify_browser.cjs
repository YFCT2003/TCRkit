// node tests/verify_browser.cjs <wheel check directory> <new artifact directory>
// Requires an existing Playwright installation and Chrome. Never sends a print job.
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

async function checkLayout(page, artifacts, mode, width, height) {
  await page.setViewportSize({ width, height });
  const mobile = width === 390;
  const menu = page.locator("#menu");
  const nav = page.locator("nav");
  const top = page.locator(".brand");
  const screenshot = name => page.screenshot({ path: path.join(artifacts, mode + "-" + width + "-" + name + ".png") });
  const fits = () => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth);
  await top.click();
  assert.equal(await menu.isVisible(), mobile);
  assert.equal(await nav.isVisible(), !mobile);
  assert.ok(await fits());
  await screenshot("intro");
  const links = await page.locator("nav a").all();
  assert.equal(links.length, mode === "build" ? 13 : 4);
  const metrics = await page.locator(".metrics a").all();
  assert.equal(metrics.length, mode === "build" ? 3 : 2);
  for (const link of [...metrics, ...links]) {
    const metric = await link.evaluate(a => !!a.closest(".metrics"));
    if (metric) await top.click();
    else if (mobile) {
      await menu.click();
      assert.equal(await menu.getAttribute("aria-expanded"), "true");
    }
    const hash = await link.getAttribute("href");
    await link.click();
    await page.waitForURL(url => url.hash === hash);
    await page.waitForFunction(hash => document.querySelector("nav [aria-current]")?.hash === hash,
      hash, { timeout: 3000 });
    assert.equal(await nav.locator("[aria-current]").count(), 1);
    assert.equal(await nav.isVisible(), !mobile);
    const title = await page.locator(hash + " .heading").boundingBox();
    const bar = await page.locator(".tools").boundingBox();
    const offset = bar.width === width ? bar.y + bar.height : 0;
    assert.ok(title.y >= offset && title.y + title.height <= height, hash);
    assert.ok(await fits(), hash);
    const chart = await page.locator(hash + " figure .scroll").boundingBox();
    const section = await page.locator(hash).boundingBox();
    const side = width > 1200 && ["#hla", "#splits"].includes(hash);
    assert.equal(chart.x > title.x + 1, side, hash);
    if (!side) assert.ok(Math.abs(chart.width - section.width) < 1, hash);
    const scrolls = await page.locator(hash + " figure .scroll").evaluate(el => el.scrollWidth > el.clientWidth);
    assert.equal(scrolls, mobile, hash + " at " + width);
    if (!metric && ["#hla", "#splits", "#lengths", "#epitope_umap"].includes(hash))
      await screenshot(hash.slice(1));
  }
  // Scroll without changing the fragment. A stale hash must not pin the highlight.
  await page.locator("#epitope").evaluate(el => el.scrollIntoView());
  await page.waitForSelector('nav a[href="#epitope"][aria-current="location"]', { state: "attached", timeout: 3000 });
}

async function check(browser, source, artifacts, build) {
  const mode = build ? "build" : "inspect";
  const copy = path.join(artifacts, mode);
  await fs.mkdir(copy);
  const file = path.join(copy, "report.html");
  await fs.copyFile(path.join(source, "report.html"), file);
  const context = await browser.newContext({ offline: true });
  const page = await context.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  page.on("request", request => {
    if (request.url() !== pathToFileURL(file).href && !request.url().startsWith("data:"))
      errors.push(request.url());
  });
  await page.goto(pathToFileURL(file).href);
  assert.equal(await page.evaluate(() => navigator.onLine), false);
  const count = build ? 13 : 4;
  assert.equal(await page.locator("img").count(), count);
  assert.ok(await page.locator("img").evaluateAll(imgs => imgs.every(i => i.naturalWidth)));
  for (const width of [1440, 1200, 1201, 390])
    await checkLayout(page, artifacts, mode, width, width === 390 ? 844 : 900);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.locator('nav a[href="#cdr3"]').click();
  await page.locator("#cdr3 summary").first().click();
  assert.equal(await page.locator("details[open]").count(), 1);
  if (build) {
    const unchanged = () => page.locator(".metrics, #overlap, #distance").allTextContents();
    const all = await unchanged();
    for (const split of ["internal_test", "train", "external_test"]) {
      await page.selectOption("#split", split);
      assert.deepEqual(await page.locator("#splits tr[data-split]:visible").evaluateAll(
        rows => rows.map(row => row.dataset.split)), [split]);
      assert.equal(await page.locator("[data-split]:not([hidden])").evaluateAll(
        (rows, chosen) => rows.every(row => row.dataset.split === chosen), split), true);
      assert.deepEqual(await unchanged(), all);
      assert.equal(await page.locator("figure:visible").count(), count);
      assert.equal(await page.locator("#overlap [hidden]:not(a), #distance [hidden]:not(a)").count(), 0);
    }
  }
  for (const link of await page.locator("a[download]").all()) {
    const name = await link.getAttribute("download");
    // Test individual user actions without triggering Chrome's burst limit.
    await new Promise(resolve => setTimeout(resolve, 250));
    await link.evaluate(a => a.scrollIntoView({ block: "center" }));
    const [download] = await Promise.all([page.waitForEvent("download", {timeout: 8000}), link.click()]);
    const original = path.join(source, "figures", name);
    assert.equal(download.suggestedFilename(), path.basename(original));
    assert.deepEqual(await fs.readFile(await download.path()), await fs.readFile(original));
  }
  await page.setViewportSize({ width: 375, height: 780 });
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.locator(".brand").click();
  await page.screenshot({ path: path.join(artifacts, mode + "-mobile.png") });
  // Check the button independently of the headless browser's print dialog.
  await page.evaluate(() => { window.print = () => { window.printRequested = true; }; });
  await page.click("#print");
  assert.ok(await page.evaluate(() => window.printRequested));
  await page.evaluate(() => {
    window.addEventListener("beforeprint", () => {
      window.printReady = !document.querySelector("details:not([open]), [data-split][hidden]");
    });
  });
  await page.pdf({ path: path.join(artifacts, mode + ".pdf"), format: "A4" });
  assert.ok(await page.evaluate(() => window.printReady));
  assert.equal(await page.locator("details[open]").count(), 1);
  assert.equal(await page.locator("#cdr3 details[open]").count(), 1);
  if (build) {
    assert.equal(await page.inputValue("#split"), "external_test");
    assert.deepEqual(await page.locator("#splits tr[data-split]:visible").evaluateAll(
      rows => rows.map(row => row.dataset.split)), ["external_test"]);
  }
  assert.deepEqual(errors, []);
  console.log(mode, count, "offline figures and downloads verified");
  await context.close();
}

(async () => {
  const [root, artifacts] = process.argv.slice(2).map(p => path.resolve(p));
  await fs.mkdir(artifacts);
  const browser = await chromium.launch({ channel: "chrome" });
  try {
    console.log("Chrome", browser.version());
    await check(browser, path.join(root, "inspect"), artifacts, false);
    await check(browser, path.join(root, "output/report"), artifacts, true);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
