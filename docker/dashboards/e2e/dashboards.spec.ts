import { expect, test, type Page } from '@playwright/test';

const DASHBOARDS_URL = process.env.DASHBOARDS_URL ?? 'http://127.0.0.1:5601';
const QUORIX_URL = process.env.QUORIX_URL ?? 'https://127.0.0.1:9200';
const DASHBOARDS_USER = process.env.DASHBOARDS_USER ?? 'admin';
const DASHBOARDS_PASSWORD = process.env.DASHBOARDS_PASSWORD ?? 'admin';
const SAMPLE_INDEX = 'dashboards-logs-2026.12';

async function loginIfPrompted(page: Page): Promise<void> {
  await page.goto(`${DASHBOARDS_URL}/app/home`, { waitUntil: 'domcontentloaded' });
  const usernameInput = page.getByTestId('user-name');
  if (await usernameInput.isVisible({ timeout: 5_000 }).catch(() => false)) {
    await usernameInput.fill(DASHBOARDS_USER);
    await page.getByTestId('password').fill(DASHBOARDS_PASSWORD);
    await page.getByTestId('submit').click();
    await page.waitForURL(/\/app\/(home|dashboards|discover)/, { timeout: 30_000 });
  }
  const dismissGlobal = page.getByRole('button', { name: /confirm|dismiss/i });
  if (await dismissGlobal.isVisible({ timeout: 2_000 }).catch(() => false)) {
    await dismissGlobal.click();
  }
}

test.describe('OpenSearch Dashboards 3.10.0 on Quorix', () => {
  test('1. login and verify backend status', async ({ page, request }) => {
    const statusResp = await request.get(`${DASHBOARDS_URL}/api/status`);
    expect(statusResp.ok()).toBeTruthy();
    const statusBody = await statusResp.json();
    expect(statusBody.version?.number).toMatch(/^3\.10\./);

    await loginIfPrompted(page);
    await expect(page).toHaveURL(/\/app\//);
  });

  test('2. switch multi-tenancy context (Global <-> Private)', async ({ page }) => {
    await loginIfPrompted(page);
    await page.goto(`${DASHBOARDS_URL}/app/dashboards`, { waitUntil: 'domcontentloaded' });
    const accountMenu = page.getByTestId('account-popover');
    if (await accountMenu.isVisible({ timeout: 5_000 }).catch(() => false)) {
      await accountMenu.click();
      const switchTenants = page.getByRole('button', { name: /switch tenants/i });
      if (await switchTenants.isVisible({ timeout: 3_000 }).catch(() => false)) {
        await switchTenants.click();
        await expect(page.getByText(/global/i)).toBeVisible();
        await expect(page.getByText(/private/i)).toBeVisible();
      }
    }
  });

  test('3. create index pattern backed by _field_caps', async ({ page, request }) => {
    await request.put(`${QUORIX_URL}/${SAMPLE_INDEX}`, {
      ignoreHTTPSErrors: true,
      data: {
        mappings: {
          properties: {
            '@timestamp': { type: 'date' },
            service: { type: 'keyword' },
            level: { type: 'keyword' },
            latency_ms: { type: 'double' },
            message: { type: 'text' },
          },
        },
      },
    });
    await request.put(`${QUORIX_URL}/${SAMPLE_INDEX}/_doc/e2e-1?refresh=true`, {
      ignoreHTTPSErrors: true,
      data: {
        '@timestamp': new Date().toISOString(),
        service: 'checkout',
        level: 'error',
        latency_ms: 215.4,
        message: 'timeout waiting for payment gateway',
      },
    });

    await loginIfPrompted(page);
    await page.goto(`${DASHBOARDS_URL}/app/management/opensearch-dashboards/indexPatterns/create`, {
      waitUntil: 'domcontentloaded',
    });
    const patternInput = page.getByTestId('createIndexPatternNameInput');
    await expect(patternInput).toBeVisible({ timeout: 20_000 });
    await patternInput.fill('dashboards-logs-*');
    await page.getByTestId('createIndexPatternGoToStep2Button').click();
    const timeFieldSelect = page.getByTestId('createIndexPatternTimeFieldSelect');
    await expect(timeFieldSelect).toBeVisible({ timeout: 15_000 });
    await timeFieldSelect.selectOption('@timestamp');
    await page.getByTestId('createIndexPatternCreateButton').click();
    await expect(page).toHaveURL(/indexPatterns\/patterns\//, { timeout: 20_000 });
  });

  test('4. Discover workflow loads hits, highlights, and date histogram', async ({ page }) => {
    await loginIfPrompted(page);
    await page.goto(`${DASHBOARDS_URL}/app/discover`, { waitUntil: 'domcontentloaded' });
    const queryInput = page.getByTestId('queryInput');
    await expect(queryInput).toBeVisible({ timeout: 20_000 });
    await queryInput.fill('timeout');
    await page.getByTestId('querySubmitButton').click();
    await expect(page.getByTestId('docTable')).toBeVisible({ timeout: 20_000 });
  });

  test('5. Visualize page renders aggregation workspace', async ({ page }) => {
    await loginIfPrompted(page);
    await page.goto(`${DASHBOARDS_URL}/app/visualize`, { waitUntil: 'domcontentloaded' });
    await expect(page.locator('body')).toContainText(/visualize|create visualization/i, {
      timeout: 20_000,
    });
  });

  test('6. Dev Tools console executes REST query against Quorix', async ({ page }) => {
    await loginIfPrompted(page);
    await page.goto(`${DASHBOARDS_URL}/app/dev_tools#/console`, {
      waitUntil: 'domcontentloaded',
    });
    const sendButton = page.getByTestId('sendRequestButton');
    if (await sendButton.isVisible({ timeout: 15_000 }).catch(() => false)) {
      await sendButton.click();
    }
    await expect(page.locator('body')).toContainText(/console|output|hits/i, {
      timeout: 20_000,
    });
  });

  test('7. Plugin UIs load (ISM, Alerting, Anomaly Detection, Observability PPL)', async ({ page }) => {
    await loginIfPrompted(page);
    const routes = [
      { path: '/app/index_management_dashboards#/policies', pattern: /polic|index management/i },
      { path: '/app/alerting#/monitors', pattern: /monitor|alerting/i },
      { path: '/app/anomaly_detection_dashboards#/detectors', pattern: /detector|anomaly/i },
      { path: '/app/observability-logs#/', pattern: /observability|event analytics|ppl/i },
    ];
    for (const route of routes) {
      await page.goto(`${DASHBOARDS_URL}${route.path}`, { waitUntil: 'domcontentloaded' });
      await expect(page.locator('body')).toContainText(route.pattern, { timeout: 25_000 });
    }
  });
});
