import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";

const big = (page: Page) => page.locator(".read h2 b");
const order = async (page: Page) => (await page.locator(".read em").allTextContents()).map((t) => Number.parseInt(t, 10));
test.beforeEach(async ({ page }) => {
  await page.goto("/");
  await expect(page.locator(".about")).toContainText("Toulouse-Lautrec");
});

test("the first view is ready without the model and passes the accessibility check", async ({ page }) => {
  await expect(big(page)).toHaveText(/^\d+%$/);
  const r = await new AxeBuilder({ page }).analyze();
  expect(r.violations.map((v) => `${v.id}: ${v.nodes[0].html.slice(0, 120)}`)).toEqual([]);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});
test("the model in the browser agrees with the one that was tested", async ({ page }) => {
  // The samples were scored by the Python version. Opening the same picture runs it here instead.
  const before = await order(page);
  await page.locator("input[type=file]").setInputFiles("public/samples/poster.jpg");
  await expect(page.locator(".about")).toContainText("stayed on your device", { timeout: 60_000 });
  const after = await order(page);
  expect(after.length).toBe(before.length);
  for (const [i, v] of before.entries()) expect(Math.abs(v - after[i])).toBeLessThanOrEqual(2);
});
test("moment and view buttons work together", async ({ page }) => {
  const early = await big(page).textContent();
  await page.getByRole("button", { name: "First three seconds" }).click();
  await expect(big(page)).not.toHaveText(early as string);
  const shot = () => page.locator(".frame canvas").evaluate((c: HTMLCanvasElement) => c.toDataURL().length);
  await page.waitForTimeout(700);
  const eyes = await shot();
  await page.getByRole("button", { name: "Heat" }).click();
  await page.waitForTimeout(200);
  expect(await shot()).not.toBe(eyes);
});
test("every sample opens", async ({ page }) => {
  for (const [name, about] of [
    ["A map", "Shady Side"],
    ["A web page", "Four Tries"],
    ["A phone screen", "on a phone"],
  ]) {
    await page.getByRole("button", { name }).click();
    await expect(page.locator(".about")).toContainText(about);
  }
});
test("the box can be moved and resized by keyboard", async ({ page }) => {
  const box = page.getByRole("group", { name: /Measuring box/ });
  await box.focus();
  const wide = async () => (await box.boundingBox())?.height ?? 0;
  const was = await wide();
  await page.keyboard.press("Shift+ArrowDown");
  await expect.poll(wide).toBeGreaterThan(was);
  await expect(page.locator(".read h2")).toContainText("your box");
});
test("a box can be drawn with a mouse or placed with a tap", async ({ page, isMobile }) => {
  const frame = page.locator(".frame");
  await frame.scrollIntoViewIfNeeded();
  const b = await frame.boundingBox();
  if (!b) throw new Error("no frame");
  if (isMobile) await frame.tap({ position: { x: b.width * 0.5, y: b.height * 0.8 } });
  else {
    await page.mouse.move(b.x + b.width * 0.3, b.y + b.height * 0.6);
    await page.mouse.down();
    await page.mouse.move(b.x + b.width * 0.6, b.y + b.height * 0.8, { steps: 4 });
    await page.mouse.up();
    await expect(page.locator(".read h2 + p")).toContainText("6% of the design");
  }
  await expect(page.locator(".read h2")).toContainText("your box");
});
test("a file that is not a picture is explained", async ({ page }) => {
  await page.locator("input[type=file]").setInputFiles({ name: "notes.png", mimeType: "image/png", buffer: Buffer.from("not a picture") });
  await expect(page.getByRole("alert")).toContainText("did not open as a picture");
});
test("a model that does not load is explained", async ({ page }) => {
  await page.route("**/glance.onnx", (r) => r.fulfill({ status: 503 }));
  await page.locator("input[type=file]").setInputFiles("public/samples/poster.jpg");
  await expect(page.getByRole("alert")).toContainText("model did not load", { timeout: 30_000 });
});
