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

test('search dialog labeling, live regions, error alert and focus return', async ({ page }) => {
  let releaseSearch
  await page.route('**/assets/search.json', async (route) => {
    await new Promise((resolve) => {
      releaseSearch = resolve
    })
    await route.continue()
  })
  await page.goto('./')
  const trigger = page.locator('header .find')
  await trigger.click()
  const dialog = page.getByRole('dialog', { name: 'Search documentation' })
  await expect(dialog).toBeVisible()
  const input = dialog.getByLabel('Search documentation')
  await expect(input).toBeFocused()
  await expect(input).toHaveAttribute('id', 'docs-search-input')
  await expect(dialog.locator('label[for="docs-search-input"] button')).toHaveCount(0)
  const status = dialog.getByRole('status')
  await expect(status).toHaveAttribute('aria-live', 'polite')
  await expect(status).toHaveText('Loading…')
  releaseSearch()
  await expect(dialog.getByRole('link').first()).toBeVisible()
  await expect(status).toHaveText('')
  await input.fill('xyznonexistentterm12345')
  await expect(status).toHaveText('No matches. Try a different term.')
  await dialog.getByRole('button', { name: 'Close search' }).click()
  await expect(dialog).toBeHidden()
  await expect(trigger).toBeFocused()

  // Escape also returns focus to the trigger that opened search.
  await trigger.click()
  await expect(dialog).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(dialog).toBeHidden()
  await expect(trigger).toBeFocused()
})

test('search dialog announces fetch failures with role=alert', async ({ page }) => {
  await page.route('**/assets/search.json', (route) => route.abort())
  await page.goto('./')
  await page.locator('header .find').click()
  const dialog = page.getByRole('dialog', { name: 'Search documentation' })
  await expect(dialog.getByRole('alert')).toHaveText('Search is unavailable. Use the navigation.')
})

test('mobile navigation drawer traps focus, marks background inert and restores focus', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 820 })
  await page.goto('./')
  const menuBtn = page.locator('header .menubtn')
  await expect(menuBtn).toHaveAttribute('aria-controls', 'navigation')
  await expect(menuBtn).toHaveAttribute('aria-expanded', 'false')

  // Open and verify dialog semantics, inert background, and Tab/Shift+Tab trapping.
  await menuBtn.click()
  const drawer = page.locator('.sidebar.open')
  await expect(drawer).toHaveAttribute('role', 'dialog')
  await expect(drawer).toHaveAttribute('aria-modal', 'true')
  await expect(drawer).toHaveAttribute('aria-label', 'Navigation')
  await expect(menuBtn).toHaveAttribute('aria-expanded', 'true')
  await expect
    .poll(() => page.evaluate(() => document.querySelector('.sidebar').contains(document.activeElement)))
    .toBe(true)

  const backgroundInert = await page.evaluate(() =>
    ['header', 'main', 'aside'].map((sel) => {
      const el = document.querySelector(sel)
      return { sel, inert: el.inert, hidden: el.getAttribute('aria-hidden') }
    }),
  )
  for (const item of backgroundInert) {
    expect(item.inert).toBe(true)
    expect(item.hidden).toBe('true')
  }

  // Shift+Tab from first focusable wraps to last inside drawer; Tab from last wraps to first.
  await page.keyboard.press('Shift+Tab')
  expect(
    await page.evaluate(() => document.querySelector('.sidebar').contains(document.activeElement)),
  ).toBe(true)
  await page.keyboard.press('Tab')
  expect(
    await page.evaluate(() => document.querySelector('.sidebar').contains(document.activeElement)),
  ).toBe(true)

  // Close with Escape -> focus returns to .menubtn and background is no longer inert.
  await page.keyboard.press('Escape')
  await expect(page.locator('.sidebar.open')).toHaveCount(0)
  await expect(menuBtn).toBeFocused()
  expect(await page.evaluate(() => document.querySelector('header').inert)).toBe(false)
  expect(await page.evaluate(() => document.querySelector('main').inert)).toBe(false)

  // Close via .mobilehead button -> focus returns to .menubtn.
  await menuBtn.click()
  await expect(drawer).toBeVisible()
  await drawer.locator('.mobilehead button').click()
  await expect(page.locator('.sidebar.open')).toHaveCount(0)
  await expect(menuBtn).toBeFocused()

  // Close via scrim click -> focus returns to .menubtn.
  await menuBtn.click()
  await expect(drawer).toBeVisible()
  await page.locator('.scrim').click({ position: { x: 350, y: 400 } })
  await expect(page.locator('.sidebar.open')).toHaveCount(0)
  await expect(menuBtn).toBeFocused()

  // Resizing wider than 840px while open releases inert automatically.
  await menuBtn.click()
  await expect(drawer).toBeVisible()
  await page.setViewportSize({ width: 1270, height: 790 })
  await expect(page.locator('.sidebar.open')).toHaveCount(0)
  expect(await page.evaluate(() => document.querySelector('header').inert)).toBe(false)
  expect(await page.evaluate(() => document.querySelector('main').inert)).toBe(false)
  expect(await page.evaluate(() => document.querySelector('aside').inert)).toBe(false)
})

test('full-screen 3D viewer traps focus in place, exposes canvas role and restores focus', async ({ page }) => {
  await page.goto('pipeline/flattening/')
  const canvas = page.locator('.host[data-ready=true] canvas')
  await expect(canvas).toBeVisible({ timeout: 10000 })
  await expect(canvas).toHaveAttribute('role', 'application')

  await page.evaluate(() => {
    window.__viewerCanvas = document.querySelector('.host canvas')
  })

  const fullScreenBtn = page.getByRole('button', { name: 'Full screen' })
  await fullScreenBtn.click()
  const viewerDialog = page.locator('.viewer.large')
  await expect(viewerDialog).toHaveAttribute('role', 'dialog')
  await expect(viewerDialog).toHaveAttribute('aria-modal', 'true')
  await expect(viewerDialog).toHaveAttribute('aria-label', 'Full-screen 3D viewer')

  // Canvas stays mounted in place (same node, no WebGL context loss).
  expect(
    await page.evaluate(() => document.querySelector('.host canvas') === window.__viewerCanvas),
  ).toBe(true)
  expect(await page.evaluate(() => document.querySelector('header').inert)).toBe(true)

  // Cycling Tab keeps focus inside .viewer.large.
  for (let i = 0; i < 12; i++) {
    await page.keyboard.press('Tab')
    expect(
      await page.evaluate(() => document.querySelector('.viewer.large').contains(document.activeElement)),
    ).toBe(true)
  }

  await page.keyboard.press('Escape')
  await expect(page.locator('.viewer.large')).toHaveCount(0)
  await expect(page.getByRole('button', { name: 'Full screen' })).toBeFocused()
  expect(await page.evaluate(() => document.querySelector('header').inert)).toBe(false)
  expect(
    await page.evaluate(() => document.querySelector('.host canvas') === window.__viewerCanvas),
  ).toBe(true)
})

test('copy buttons announce status via shared live region and expose updated labels', async ({ page }) => {
  await page.addInitScript(() => {
    window.__copied = []
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: {
        writeText: async (text) => {
          window.__copied.push(text)
        },
      },
    })
  })
  await page.goto('notebooks/real-ct/')
  const announcer = page.locator('body > [role="status"][aria-live="polite"]')
  await expect(announcer).toHaveCount(1)

  const copyLink = page.locator('.copy')
  await copyLink.click()
  await expect(announcer).toHaveText('Link copied')
  await expect(copyLink).toContainText('Copied')

  const copyCode = page.locator('.copy-code').first()
  await expect(copyCode).not.toHaveAttribute('aria-label')
  await expect(copyCode).toHaveAccessibleName('Copy code')
  await copyCode.click()
  await expect(announcer).toHaveText('Code copied')
  await expect(copyCode).toHaveAccessibleName('Copied code')
})

test('aside precedes main in DOM and focus order at 1024px and 320px, skip link focuses main, and desktop keeps three columns', async ({
  page,
}) => {
  for (const viewport of [
    { width: 320, height: 720, mode: 'flex' },
    { width: 1024, height: 720, mode: 'grid' },
  ]) {
    await page.setViewportSize({ width: viewport.width, height: viewport.height })
    for (const { path, stage } of [
      { path: 'pipeline/flattening/', stage: true },
      { path: 'ref/sdk/', stage: false },
    ]) {
      await page.goto(path)
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
        viewport.width,
      )

      // DOM order inside .shell places <aside> before <main> with no CSS order or grid-row inversion.
      const orderInfo = await page.evaluate(() => {
        const aside = document.querySelector('.shell > aside')
        const main = document.querySelector('.shell > main#portal-top')
        const asideStyle = getComputedStyle(aside)
        const mainStyle = getComputedStyle(main)
        const asideRect = aside.getBoundingClientRect()
        const mainRect = main.getBoundingClientRect()
        return {
          asideBeforeMain: Boolean(aside.compareDocumentPosition(main) & Node.DOCUMENT_POSITION_FOLLOWING),
          asideBottom: asideRect.bottom,
          mainTop: mainRect.top,
          asideGridRow: asideStyle.gridRowStart,
          mainGridRow: mainStyle.gridRowStart,
          asideOrder: asideStyle.order,
          mainOrder: mainStyle.order,
        }
      })
      expect(orderInfo.asideBeforeMain).toBe(true)
      expect(orderInfo.asideBottom).toBeLessThanOrEqual(orderInfo.mainTop + 1)
      if (viewport.mode === 'grid') {
        expect(orderInfo.asideGridRow).toBe('auto')
        expect(orderInfo.mainGridRow).toBe('auto')
      } else {
        expect(orderInfo.asideOrder).toBe('0')
        expect(orderInfo.mainOrder).toBe('0')
      }

      // Tabbing from the page header reaches aside TOC summary before any link or button inside <main>.
      const themeBtn = page.locator('header button.icon').last()
      await themeBtn.focus()
      await expect(themeBtn).toBeFocused()
      let reachedSummary = false
      let reachedMainFirst = false
      for (let step = 0; step < 80; step++) {
        await page.keyboard.press('Tab')
        const state = await page.evaluate(() => {
          const active = document.activeElement
          return {
            isSummary: active === document.querySelector('aside details.toc-disclosure > summary'),
            inMain: Boolean(document.querySelector('main')?.contains(active)),
          }
        })
        if (state.isSummary) {
          reachedSummary = true
          break
        }
        if (state.inMain) {
          reachedMainFirst = true
          break
        }
      }
      expect(reachedMainFirst).toBe(false)
      expect(reachedSummary).toBe(true)

      // On stage pages, Tab visits Open notebook and Notebook setup before entering <main>.
      if (stage) {
        await page.keyboard.press('Tab')
        await expect(page.locator('aside a[data-notebook]')).toBeFocused()
        await page.keyboard.press('Tab')
        await expect(page.locator('aside').getByRole('link', { name: 'Notebook setup' })).toBeFocused()
      }
      await page.keyboard.press('Tab')
      expect(
        await page.evaluate(() => document.querySelector('main').contains(document.activeElement)),
      ).toBe(true)

      // Activating "Skip to content" focuses #portal-top and the next Tab enters <main> directly.
      const skip = page.locator('a.skip')
      await skip.focus()
      await expect(skip).toBeFocused()
      await page.keyboard.press('Enter')
      await expect(page.locator('main#portal-top')).toBeFocused()
      await page.keyboard.press('Tab')
      await expect(page.locator('main .crumb a').first()).toBeFocused()
    }
  }

  // Desktop 1280x800 keeps three left-to-right columns with sticky sidebars and working skip link.
  await page.setViewportSize({ width: 1280, height: 800 })
  await page.goto('pipeline/flattening/')
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(1280)
  const desktop = await page.evaluate(() => {
    const sidebar = document.querySelector('.shell > .sidebar')
    const main = document.querySelector('.shell > main#portal-top')
    const aside = document.querySelector('.shell > aside')
    return {
      sidebarRect: sidebar.getBoundingClientRect().toJSON(),
      mainRect: main.getBoundingClientRect().toJSON(),
      asideRect: aside.getBoundingClientRect().toJSON(),
      sidebarPosition: getComputedStyle(sidebar).position,
      asidePosition: getComputedStyle(aside).position,
    }
  })
  expect(desktop.sidebarRect.left).toBeLessThan(desktop.mainRect.left)
  expect(desktop.mainRect.left).toBeLessThan(desktop.asideRect.left)
  expect(desktop.sidebarRect.right).toBeLessThanOrEqual(desktop.mainRect.left + 1)
  expect(desktop.mainRect.right).toBeLessThanOrEqual(desktop.asideRect.left + 1)
  expect(Math.abs(desktop.sidebarRect.top - desktop.mainRect.top)).toBeLessThanOrEqual(1)
  expect(Math.abs(desktop.mainRect.top - desktop.asideRect.top)).toBeLessThanOrEqual(1)
  expect(desktop.sidebarPosition).toBe('sticky')
  expect(desktop.asidePosition).toBe('sticky')

  const skip = page.locator('a.skip')
  await skip.focus()
  await page.keyboard.press('Enter')
  await expect(page.locator('main#portal-top')).toBeFocused()
  await page.keyboard.press('Tab')
  await expect(page.locator('main .crumb a').first()).toBeFocused()
})

test('header search button matches visible label across viewports and active nav exposes aria-current', async ({
  page,
}) => {
  for (const [path, section] of [
    ['./', 'Documentation'],
    ['ref/commands/', 'API Reference'],
    ['notebooks/patch/', 'Notebooks'],
  ]) {
    await page.goto(path)
    const currentLinks = page.locator('nav[aria-label="Main"] a[aria-current="page"]')
    await expect(currentLinks).toHaveCount(1)
    await expect(currentLinks).toHaveText(section)
    await expect(currentLinks).toHaveClass(/\bcurrent\b/)
  }

  for (const viewport of [
    { width: 1270, height: 790 },
    { width: 390, height: 820 },
  ]) {
    await page.setViewportSize(viewport)
    await page.goto('./')
    const searchBtn = page.getByRole('button', { name: 'Search docs' })
    await expect(searchBtn).toBeVisible()
    await expect(searchBtn.locator('kbd')).toHaveAttribute('aria-hidden', 'true')
    await searchBtn.click()
    const dialog = page.getByRole('dialog', { name: 'Search documentation' })
    await expect(dialog).toBeVisible()
    await page.keyboard.press('Escape')
    await expect(dialog).toBeHidden()
    await expect(searchBtn).toBeFocused()
  }
})

test('3D viewer exposes inset focus ring and overlay rotation buttons across viewports and render paths', async ({
  page,
}) => {
  const readTriad = () =>
    page.evaluate(() =>
      Array.from(document.querySelectorAll('.triad line')).map((line) => [
        Number(line.getAttribute('x2')),
        Number(line.getAttribute('y2')),
      ]),
    )
  const triadDelta = (a, b) =>
    a.reduce((sum, [x, y], i) => sum + Math.hypot(x - b[i][0], y - b[i][1]), 0)
  const boxesOverlap = (a, b) =>
    !(a.x + a.width <= b.x || b.x + b.width <= a.x || a.y + a.height <= b.y || b.y + b.height <= a.y)

  await page.setViewportSize({ width: 1024, height: 720 })
  await page.goto('pipeline/flattening/')
  const canvas = page.locator('.host[data-ready=true] canvas')
  await expect(canvas).toBeVisible({ timeout: 10000 })

  // Keyboard focus onto canvas renders an unclipped inset focus ring in dark, light, full-screen, and forced-colors modes.
  const tabToCanvas = async (fromLocator) => {
    await fromLocator.focus()
    for (let i = 0; i < 6; i++) {
      await page.keyboard.press('Tab')
      if (await canvas.evaluate((el) => document.activeElement === el)) return
    }
  }
  const syntheticTab = page.getByRole('tab', { name: 'Synthetic', exact: true })
  await tabToCanvas(syntheticTab)
  await expect(canvas).toBeFocused()
  for (const check of [
    { theme: 'dark', fullScreen: false, forcedColors: 'none' },
    { theme: 'light', fullScreen: false, forcedColors: 'none' },
    { theme: 'dark', fullScreen: true, forcedColors: 'none' },
    { theme: 'dark', fullScreen: false, forcedColors: 'active' },
  ]) {
    await page.emulateMedia({ forcedColors: check.forcedColors })
    await page.evaluate((theme) => {
      document.documentElement.dataset.theme = theme
    }, check.theme)
    if (check.fullScreen) {
      await page.getByRole('button', { name: 'Full screen' }).click()
      await expect(page.locator('.viewer.large')).toBeVisible()
      await page.getByRole('button', { name: 'Exit full screen' }).focus()
      for (let i = 0; i < 6; i++) {
        await page.keyboard.press('Shift+Tab')
        if (await canvas.evaluate((el) => document.activeElement === el)) break
      }
      await expect(canvas).toBeFocused()
    } else {
      await tabToCanvas(syntheticTab)
      await expect(canvas).toBeFocused()
    }
    const style = await canvas.evaluate((el) => {
      const s = getComputedStyle(el)
      return {
        outlineStyle: s.outlineStyle,
        outlineWidth: Number.parseFloat(s.outlineWidth),
        outlineOffset: Number.parseFloat(s.outlineOffset),
        boxShadow: s.boxShadow,
      }
    })
    expect(style.outlineStyle).toBe('solid')
    expect(style.outlineWidth).toBeGreaterThanOrEqual(3)
    expect(style.outlineOffset).toBeLessThanOrEqual(-6)
    if (check.forcedColors === 'none') {
      expect(style.boxShadow).toContain('inset')
    }
    if (check.fullScreen) {
      await page.keyboard.press('Escape')
      await expect(page.locator('.viewer.large')).toHaveCount(0)
    }
  }
  await page.emulateMedia({ forcedColors: 'none' })

  // Overlay rotation group exposes four accessible buttons with >= 32x32 desktop targets.
  const rotateGroup = page.getByRole('group', { name: 'Rotate 3D view' })
  await expect(rotateGroup).toBeVisible()
  const labels = ['Tilt up', 'Rotate left', 'Rotate right', 'Tilt down']
  for (const label of labels) {
    const btn = rotateGroup.getByRole('button', { name: label })
    await expect(btn).toBeVisible()
    const box = await btn.boundingBox()
    expect(box.width).toBeGreaterThanOrEqual(32)
    expect(box.height).toBeGreaterThanOrEqual(32)
  }

  // Clicking and keyboard-activating rotation buttons updates .triad; Reset view restores default orientation.
  const initialTriad = await readTriad()
  for (const label of labels) {
    const before = await readTriad()
    await rotateGroup.getByRole('button', { name: label }).click()
    const after = await readTriad()
    expect(triadDelta(before, after)).toBeGreaterThan(0.5)
  }
  const beforeEnter = await readTriad()
  await rotateGroup.getByRole('button', { name: 'Rotate left' }).focus()
  await page.keyboard.press('Enter')
  const afterEnter = await readTriad()
  expect(triadDelta(beforeEnter, afterEnter)).toBeGreaterThan(0.5)

  await page.getByRole('button', { name: 'Reset view' }).click()
  const resetTriad = await readTriad()
  expect(triadDelta(initialTriad, resetTriad)).toBeLessThan(0.01)

  // Updated hint and legend mention buttons and arrow keys alongside dragging.
  await expect(page.locator('.hint')).toContainText(/buttons/i)
  await expect(page.locator('.hint')).toContainText(/arrow keys/i)
  const legend = page.locator('details.legend')
  await legend.locator('summary').click()
  await expect(legend).toContainText(/rotation buttons/i)
  await expect(legend).toContainText(/arrow keys/i)

  // Desktop 1024px non-overlap check.
  const rotateBoxDesktop = await rotateGroup.boundingBox()
  for (const sel of ['.chip', '.triad', '.tools', '.zoom', '.hint']) {
    const other = await page.locator(sel).boundingBox()
    expect(boxesOverlap(rotateBoxDesktop, other)).toBe(false)
  }

  // 320px narrow viewport: >= 29x29 targets, no horizontal overflow, no overlap with other overlays.
  await page.setViewportSize({ width: 320, height: 640 })
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320)
  for (const label of labels) {
    const box = await rotateGroup.getByRole('button', { name: label }).boundingBox()
    expect(box.width).toBeGreaterThanOrEqual(29)
    expect(box.height).toBeGreaterThanOrEqual(29)
  }
  const rotateBoxMobile = await rotateGroup.boundingBox()
  for (const sel of ['.chip', '.triad', '.tools', '.zoom']) {
    const other = await page.locator(sel).boundingBox()
    expect(boxesOverlap(rotateBoxMobile, other)).toBe(false)
  }

  // Software 2D canvas path (WebGL2 unavailable) also rotates via buttons and updates .triad.
  await page.addInitScript(() => {
    const orig = HTMLCanvasElement.prototype.getContext
    HTMLCanvasElement.prototype.getContext = function (type, ...args) {
      if (type === 'webgl2') return null
      return orig.call(this, type, ...args)
    }
  })
  await page.setViewportSize({ width: 1024, height: 720 })
  await page.goto('pipeline/flattening/')
  await expect(page.locator('.host[data-ready=true] canvas')).toBeVisible({ timeout: 10000 })
  const swBefore = await readTriad()
  await page.getByRole('button', { name: 'Rotate right' }).click()
  const swAfter = await readTriad()
  expect(triadDelta(swBefore, swAfter)).toBeGreaterThan(0.5)
  await page.getByRole('button', { name: 'Reset view' }).click()
  expect(triadDelta(swBefore, await readTriad())).toBeLessThan(0.01)
})

test('inline article links show persistent offset underlines and thicken on hover and keyboard focus', async ({
  page,
}) => {
  const readLinkStyle = (locator) =>
    locator.evaluate((el) => {
      const style = getComputedStyle(el)
      return {
        line: style.textDecorationLine,
        thickness: style.textDecorationThickness,
        offset: style.textUnderlineOffset,
        outlineWidth: style.outlineWidth,
        outlineStyle: style.outlineStyle,
        focusVisible: el.matches(':focus-visible'),
      }
    })

  await page.goto('developers/first-workflow/')
  const inlineLink = page.locator('article p a').first()
  await expect(inlineLink).toBeVisible()

  for (const theme of ['dark', 'light']) {
    if (theme === 'light') {
      await page.getByRole('button', { name: 'Light mode' }).click()
    }
    await expect(page.locator('html')).toHaveAttribute('data-theme', theme)

    // Move pointer away and blur to measure rest state cleanly.
    await page.mouse.move(0, 0)
    await page.evaluate(() => document.activeElement?.blur())

    const rest = await readLinkStyle(inlineLink)
    expect(rest.line).toBe('underline')
    expect(rest.thickness).toBe('1px')
    expect(rest.offset).toBe('3px')

    // Hover increases underline thickness to 2px.
    await inlineLink.hover()
    const hovered = await readLinkStyle(inlineLink)
    expect(hovered.line).toBe('underline')
    expect(hovered.thickness).toBe('2px')
    await page.mouse.move(0, 0)

    // Keyboard focus triggers :focus-visible with both 2px underline and 3px outline.
    await page.keyboard.press('Tab')
    await inlineLink.focus()
    const focused = await readLinkStyle(inlineLink)
    expect(focused.focusVisible).toBe(true)
    expect(focused.line).toBe('underline')
    expect(focused.thickness).toBe('2px')
    expect(focused.outlineStyle).toBe('solid')
    expect(focused.outlineWidth).toBe('3px')
    await page.evaluate(() => document.activeElement?.blur())

    // Heading anchors and chrome navigation links remain un-underlined.
    const headerlink = page.locator('article a.headerlink').first()
    await expect(headerlink).toHaveCount(1)
    expect((await readLinkStyle(headerlink)).line).toBe('none')
    expect((await readLinkStyle(page.locator('header nav a').first())).line).toBe('none')
    expect((await readLinkStyle(page.locator('.sidebar nav a').first())).line).toBe('none')
    expect((await readLinkStyle(page.locator('aside nav a').first())).line).toBe('none')
    expect((await readLinkStyle(page.locator('footer a').first())).line).toBe('none')
  }

  // Non-prose button and card links inside article (.start-links, .reader-paths) stay un-underlined.
  await page.goto('./')
  for (const selector of ['article .start-links a', 'article .reader-paths a']) {
    const link = page.locator(selector).first()
    await expect(link).toBeVisible()
    expect((await readLinkStyle(link)).line).toBe('none')
  }

  // Explorer .links action buttons (.primary and secondary) inside article stay un-underlined.
  if (!privateSite) {
    await page.goto('pipeline/flattening/')
    await page.getByRole('tab', { name: 'Real CT', exact: true }).click()
    const primaryLink = page.locator('article .links a.primary').first()
    const secondaryLink = page.locator('article .links a:not(.primary)').first()
    await expect(primaryLink).toBeVisible()
    await expect(secondaryLink).toBeVisible()
    expect((await readLinkStyle(primaryLink)).line).toBe('none')
    expect((await readLinkStyle(secondaryLink)).line).toBe('none')
  }
})

test('skip link transfers focus to the main landmark', async ({ page }) => {
  await page.goto('./')
  const main = page.locator('main#portal-top')
  await expect(main).toHaveAttribute('tabindex', '-1')
  const skip = page.locator('a.skip')
  await skip.focus()
  await skip.press('Enter')
  await expect(main).toBeFocused()
})
