import { readFileSync } from 'node:fs'
import { test, expect } from '@playwright/test'
import { stages } from '../catalog.mjs'
import { checkLab } from './lab-cases.mjs'
const privateSite = process.env.DOCS_TEST_CT === '1'
const commandCount = JSON.parse(
  readFileSync(new URL('../../../apps/native/catalogue.json', import.meta.url), 'utf8'),
).commands.length
for (const stage of Object.keys(stages)) {
  test(stage + ' · examples and notebook links', async ({ page, request }) => {
    const errors = []
    page.on('pageerror', (error) => errors.push(error.message))
    page.on('response', (r) => {
      if (!r.ok() && r.status() !== 304) errors.push(r.url())
    })
    await page.goto('pipeline/' + stage + '/')
    await expect(page).toHaveTitle(/Sprezzatura/)
    const article = page.locator('article')
    for (const book of ['patch', 'real-ct']) {
      const link = article.locator('a[href$="/notebooks/' + book + '/#' + stage + '"]').first()
      await expect(link).toBeVisible()
      const dest = await request.get(new URL(await link.getAttribute('href'), page.url()).href)
      expect(await dest.text()).toContain('id="' + stage + '"')
    }
    for (const [mode, name] of [
      ['synthetic', 'Synthetic'],
      ['ct', 'Real CT'],
      ['fail', 'Failure case'],
    ]) {
      await page.getByRole('tab', { name, exact: true }).click()
      await expect(page.locator('[data-notebook]')).toHaveAttribute(
        'href',
        new RegExp(
          (mode === 'ct' || (privateSite && mode === 'fail') ? 'real-ct' : 'patch') + '/#' + stage + '$',
        ),
      )
      if (mode === 'ct' && !privateSite) {
        await expect(page.getByText('Build the private guide')).toBeVisible()
      } else if (stage === 'flattening') {
        const viewport = page.locator('.host[data-ready=true] canvas')
        await expect(viewport).toBeVisible({ timeout: 10000 })
        const slider = page.getByRole('slider', { name: 'Flattening progress' })
        await slider.press(mode === 'fail' ? 'Home' : 'End')
        await expect(page.locator('.timeline output')).toHaveText(mode === 'fail' ? '0%' : '100%')
        const wire = page.getByRole('button', { name: 'Wireframe' })
        await wire.click()
        await expect(wire).toHaveAttribute('aria-pressed', 'true')
        await page.getByRole('button', { name: 'Reset view' }).click()
        await expect(wire).toHaveAttribute('aria-pressed', 'false')
        await expect(page.locator('.timeline output')).toHaveText(mode === 'fail' ? '100%' : '0%')
        if (mode !== 'synthetic')
          await expect(page.locator('.chip')).toContainText(privateSite ? 'PHerc0139' : 'Synthetic')
      } else await checkLab(page, stage, mode, privateSite)
      if (privateSite && mode === 'fail') {
        const source = page.getByLabel('Failure input')
        await source.selectOption('synthetic')
        if (stage === 'flattening') await expect(page.locator('.chip')).toContainText('Synthetic')
        else await checkLab(page, stage, mode, false)
        await expect(page.locator('[data-notebook]')).toHaveAttribute(
          'href',
          new RegExp('patch/#' + stage + '$'),
        )
      }
      await page.setViewportSize({ width: 390, height: 820 })
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
      await page.setViewportSize({ width: 1270, height: 790 })
    }
    expect(errors).toEqual([])
  })
}
test('local search, theme, route filter and CT boundaries', async ({ page, request }) => {
  const index = await request.get('assets/search.json')
  expect((await index.json()).length).toBeGreaterThanOrEqual(322)
  for (const asset of ['ct/data.json', 'ct/uv.obj', 'ct-review.png'])
    expect((await request.get('assets/' + asset)).ok()).toBe(privateSite)
  await page.goto('./')
  await page.getByRole('combobox').selectOption('1')
  await expect(page.locator('#route-map tbody tr:visible')).toHaveCount(1)
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  await page.getByRole('button', { name: 'Light mode' }).click()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light')
  await page.getByRole('button', { name: 'Dark mode' }).click()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  await page.keyboard.press('Control+k')
  await page.getByRole('dialog').getByRole('textbox').fill('winding field')
  await expect(page.getByRole('dialog').getByRole('link').first()).toBeVisible()
  await page.getByRole('dialog').getByRole('link').first().click()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
})
test('guides and code remain available without scripting', async ({ browser, baseURL }) => {
  const ctx = await browser.newContext({ javaScriptEnabled: false, baseURL })
  const page = await ctx.newPage()
  await page.goto('notebooks/real-ct/#field')
  await expect(page.locator('article #field')).toBeVisible()
  await expect(page.locator('article pre').first()).toBeVisible()
  await expect(page.locator('article a[download]')).toHaveCount(1)
  await ctx.close()
})

test('deep links keep the correct section and scroll position', async ({ page }) => {
  for (const [path, section] of [
    ['ref/commands/', 'API Reference'],
    ['notebooks/patch/#flattening', 'Notebooks'],
  ]) {
    await page.goto(path)
    await expect(page.locator('header a.current')).toHaveText(section)
  }
  await page.goto('pipeline/flattening/#how-it-works')
  await expect(page.locator('.host[data-ready=true] canvas')).toBeVisible({ timeout: 10000 })
  await expect
    .poll(() =>
      page.evaluate(() => {
        const top = document.getElementById('how-it-works').getBoundingClientRect().top
        return top - document.querySelector('header').getBoundingClientRect().bottom
      }),
    )
    .toBeCloseTo(25, 0)
})

test('command links, option filters and mobile reference tables', async ({ page }) => {
  await page.goto('ref/commands/')
  const rows = page.locator('article .reference-table tbody tr:visible')
  const input = page.getByRole('searchbox', { name: 'Filter reference' })
  await expect(rows).toHaveCount(commandCount)
  await rows.getByRole('link', { name: 'reconstruct', exact: true }).click()
  await input.fill('--surface-precision')
  await expect(rows).toHaveCount(1)
  await expect(rows.first()).toContainText('fp64')
  await page.goto('ref/recipe/')
  await expect(rows).toHaveCount(451)
  await page.setViewportSize({ width: 390, height: 820 })
  await input.fill('surface.pitch_um')
  await expect(rows).toHaveCount(1)
  await expect(rows.first()).toContainText('µm')
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390)
  await input.fill('no-such-parameter')
  await expect(rows).toHaveCount(0)
  await input.fill('')
  await expect(rows).toHaveCount(451)
  await page.goto('ref/environment/')
  await input.fill('WF_CUDA_PCG_GRAPH')
  await expect(rows).toHaveCount(1)
  await page.goto('pipeline/field/#related-commands')
  await expect(page.locator('article #related-commands')).toBeVisible()
  await expect(page.locator('article a[href$="/ref/cli/field/"]').first()).toBeVisible()
})

test('320px and 1024px reflow keeps navigation, TOC disclosure, notebook links, and viewer readout accessible', async ({
  page,
}) => {
  const routes = [
    { path: './', stage: null },
    { path: 'pipeline/flattening/', stage: 'flattening' },
    { path: 'pipeline/calibration/', stage: 'calibration' },
    { path: 'ref/sdk/', stage: null },
  ]

  await page.setViewportSize({ width: 320, height: 640 })
  for (const { path, stage } of routes) {
    await page.goto(path)
    if (stage === 'flattening') {
      await expect(page.locator('.host[data-ready=true] canvas')).toBeVisible({ timeout: 10000 })
    }
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320)

    // In-flow <aside> with keyboard-operable On this page disclosure (collapsed by default at <=1050px)
    const aside = page.locator('aside')
    await expect(aside).toBeVisible()
    const disclosure = aside.locator('details.toc-disclosure')
    const summary = disclosure.locator('summary')
    await expect(summary).toBeVisible()
    await expect(disclosure).not.toHaveAttribute('open', '')
    await summary.focus()
    await page.keyboard.press('Enter')
    await expect(disclosure).toHaveAttribute('open', '')
    expect(await disclosure.locator('nav a').count()).toBeGreaterThanOrEqual(2)
    await expect(disclosure.locator('nav a').first()).toBeVisible()
    await page.keyboard.press('Space')
    await expect(disclosure).not.toHaveAttribute('open', '')

    // Stage pages expose visible Open notebook and Notebook setup links without expanding TOC
    if (stage) {
      const openNotebook = aside.locator('a[data-notebook]')
      const setupLink = aside.getByRole('link', { name: 'Notebook setup' })
      await expect(openNotebook).toBeVisible()
      await expect(setupLink).toBeVisible()
      await expect(openNotebook).toHaveAttribute('href', new RegExp('notebooks/patch/#' + stage + '$'))

      await page.getByRole('tab', { name: 'Real CT', exact: true }).click()
      await expect(openNotebook).toHaveAttribute(
        'href',
        new RegExp('notebooks/real-ct/#' + stage + '$'),
      )
      await page.getByRole('tab', { name: 'Synthetic', exact: true }).click()
      await expect(openNotebook).toHaveAttribute('href', new RegExp('notebooks/patch/#' + stage + '$'))
    }

    // Flattening viewer timeline output and rotate/zoom guidance remain available at 320px
    if (stage === 'flattening') {
      const output = page.locator('.timeline output')
      await expect(output).toBeVisible()
      await expect(output).toHaveText('0%')
      const slider = page.getByRole('slider', { name: 'Flattening progress' })
      await slider.press('End')
      await expect(output).toHaveText('100%')
      await slider.press('Home')
      await expect(output).toHaveText('0%')

      await page.getByRole('button', { name: 'Play flattening' }).click()
      await expect
        .poll(async () => Number.parseInt((await output.textContent()) || '0', 10))
        .toBeGreaterThan(0)
      await page.getByRole('button', { name: 'Pause animation' }).click()

      const legend = page.locator('details.legend')
      await legend.locator('summary').click()
      await expect(legend).toContainText(/rotate/i)
      await expect(legend).toContainText(/zoom/i)
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320)
    }

    // Navigation drawer exposes a visible, keyboard-focusable GitHub link under Resources
    await page.getByRole('button', { name: 'Navigation' }).click()
    const drawerGithub = page.locator('#navigation a[href="https://github.com/LimeGS/sprezzatura"]')
    await expect(drawerGithub).toBeVisible()
    await drawerGithub.focus()
    await expect(drawerGithub).toBeFocused()
    await page.getByRole('button', { name: 'Close navigation' }).click()
  }

  // 1024x720 tablet reflow: <aside> visible in flow with keyboard-operable TOC and stage actions
  await page.setViewportSize({ width: 1024, height: 720 })
  await page.goto('pipeline/flattening/')
  await expect(page.locator('aside')).toBeVisible()
  const tabletDisclosure = page.locator('aside details.toc-disclosure')
  await expect(tabletDisclosure).not.toHaveAttribute('open', '')
  await tabletDisclosure.locator('summary').focus()
  await page.keyboard.press('Enter')
  await expect(tabletDisclosure).toHaveAttribute('open', '')
  await expect(tabletDisclosure.locator('nav a').first()).toBeVisible()
  await expect(page.locator('aside a[data-notebook]')).toBeVisible()
  await expect(page.locator('aside').getByRole('link', { name: 'Notebook setup' })).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(1024)
})
