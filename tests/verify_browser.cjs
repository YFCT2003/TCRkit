// node tests/verify_browser.cjs <wheel check directory> <new artifact directory>
// Requires an existing Playwright installation and Chrome. Never sends a print job.
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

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
  await page.screenshot({ path: path.join(artifacts, mode + ".png") });
  const links = await page.locator("nav a").all();
  assert.equal(links.length, count);
  for (const link of links) {
    const hash = await link.getAttribute("href");
    await link.click();
    await page.waitForURL(url => url.hash === hash);
    const title = await page.locator(hash + " h2").boundingBox();
    const bar = await page.locator(".tools").boundingBox();
    assert.ok(title.y >= bar.y + bar.height && title.y < 720, hash);
  }
  await page.locator("#cdr3 summary").first().click();
  assert.equal(await page.locator("details[open]").count(), 1);
  if (build) {
    for (const split of ["internal_test", "external_test", "train"]) {
      await page.selectOption("#split", split);
      assert.deepEqual(await page.locator("#splits tr[data-split]:visible").evaluateAll(
        rows => rows.map(row => row.dataset.split)), [split]);
      assert.equal(await page.locator("[data-split]:not([hidden])").evaluateAll(
        (rows, chosen) => rows.every(row => row.dataset.split === chosen), split), true);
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
  await page.locator('a[href="#top"]').click();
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
  if (build) assert.equal(await page.locator("#splits tr[data-split]:visible").count(), 1);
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
