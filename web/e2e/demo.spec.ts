import { expect, test } from "@playwright/test";

const percent = async (text: Promise<string | null>) => Number((await text)?.replace(/[^0-9.]/g, ""));

test("the demo story: fail the top cut set and the conclusion collapses", async ({ page }) => {
  await page.goto("/");
  const headline = page.getByTestId("p-holds");
  await expect(headline).toHaveText(/%/);
  const before = await percent(headline.textContent());
  expect(before).toBeGreaterThan(50);
  await expect(page.getByTestId("bp-sentence")).toContainText("collapses if 2 studies fail");

  await page.getByTestId("cut-chip").first().click();

  await expect(headline).toHaveText(/0%/);
  expect(await percent(headline.textContent())).toBeLessThan(before);
  await expect(page.getByRole("status").filter({ hasText: "Collapsed" })).toBeVisible();
  await expect(page.getByTestId("study-S3").getByRole("switch")).toBeChecked();
});

test("turning up a shared flaw makes it a single-point cut set", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("p-holds")).toHaveText(/%/);
  const slider = page.getByTestId("shock-dataset:panel-x");
  await slider.focus();
  for (let i = 0; i < 20; i++) await slider.press("ArrowRight");
  await expect(page.getByTestId("bp-sentence")).toContainText("one shared flaw hits dataset:panel-x");
  await expect(page.getByTestId("cut-chip").first()).toContainText("dataset:panel-x");
  await expect(page.getByTestId("replicate-next")).toContainText("Confidence would move");
});

test("the URL reproduces the exact view", async ({ page, context }) => {
  await page.goto("/");
  await expect(page.getByTestId("p-holds")).toHaveText(/%/);
  await page.getByTestId("study-S1").getByRole("switch").check();
  await expect(page.getByTestId("p-holds")).not.toHaveText("79%");
  const value = await page.getByTestId("p-holds").textContent();
  await expect.poll(() => page.evaluate(() => location.hash.length)).toBeGreaterThan(10);
  const url = page.url();
  const other = await context.newPage();
  await other.goto(url);
  await expect(other.getByTestId("p-holds")).toHaveText(value ?? "");
  await expect(other.getByTestId("study-S1").getByRole("switch")).toBeChecked();
});
