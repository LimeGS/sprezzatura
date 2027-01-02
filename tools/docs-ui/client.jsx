import React from 'react'
import { hydrateRoot, createRoot } from 'react-dom/client'
import { installFilter } from './ParameterFilter.jsx'
import { Header } from './Header.jsx'
import '@fontsource-variable/inter/wght.css'
import '@fontsource/ibm-plex-mono/latin-500.css'
import './styles.css'
import '../../docs/assets/portal.css'

const header = document.querySelector('header')
const { base, section } = header.dataset
hydrateRoot(header, <Header base={base} section={section} />)
const skipLink = document.querySelector('a.skip')
if (skipLink) {
  skipLink.addEventListener('click', () => {
    const href = skipLink.getAttribute('href') || ''
    if (!href.startsWith('#')) return
    const target = document.getElementById(href.slice(1))
    if (target) target.focus({ preventScroll: true })
  })
}
const sidebar = document.querySelector('.sidebar')
sidebar.querySelector('.mobilehead button').onclick = () =>
  window.dispatchEvent(new CustomEvent('docs:close-nav'))
const selected = sidebar.querySelector('[aria-current="page"]')
if (selected && selected.offsetTop > sidebar.clientHeight - 64)
  sidebar.scrollTop = selected.offsetTop - sidebar.clientHeight / 2
const items = Array.from(document.querySelectorAll('aside nav a')).map((link) => [
  link,
  document.getElementById(decodeURIComponent(link.hash.slice(1))),
])
const tocDisclosure = document.querySelector('aside details.toc-disclosure')
if (tocDisclosure) {
  const desktopToc = window.matchMedia('(min-width: 1051px)')
  const syncToc = () => {
    tocDisclosure.open = desktopToc.matches
  }
  syncToc()
  desktopToc.addEventListener('change', syncToc)
}
function highlight() {
  let current = items[0]?.[0]
  for (const [link, target] of items)
    if (target && target.getBoundingClientRect().top <= 127) current = link
  if (window.scrollY > 0 && window.innerHeight + window.scrollY >= document.body.scrollHeight - 2)
    current = items.at(-1)[0]
  for (const [link] of items)
    if (link === current) link.setAttribute('aria-current', 'location')
    else link.removeAttribute('aria-current')
}
window.addEventListener('scroll', highlight, { passive: true })
highlight()
const announcer = document.createElement('div')
announcer.className = 'sr-only'
announcer.setAttribute('role', 'status')
announcer.setAttribute('aria-live', 'polite')
announcer.setAttribute('aria-atomic', 'true')
document.body.append(announcer)
let announceTimer
function announce(message) {
  clearTimeout(announceTimer)
  announcer.textContent = ''
  announceTimer = setTimeout(() => {
    announcer.textContent = message
  }, 10)
}
function copy(button, text, message) {
  if (!button) return
  const label = button.querySelector('[data-copy-label]') || button.lastChild
  const before = label.textContent
  let timer
  button.onclick = async () => {
    try {
      await navigator.clipboard.writeText(text())
      label.textContent = 'Copied'
      announce(message)
      clearTimeout(timer)
      timer = setTimeout(() => (label.textContent = before), 1700)
    } catch {
      window.prompt('Copy this text', text())
    }
  }
}
copy(document.querySelector('.copy'), () => location.href, 'Link copied')
for (const pre of document.querySelectorAll('article pre:has(code)')) {
  const button = document.createElement('button')
  button.type = 'button'
  button.className = 'copy-code'
  const text = document.createElement('span')
  text.dataset.copyLabel = ''
  text.textContent = 'Copy'
  const sr = document.createElement('span')
  sr.className = 'sr-only'
  sr.textContent = ' code'
  button.append(text, sr)
  const box = document.createElement('div')
  box.className = 'snippet'
  pre.replaceWith(box)
  box.append(button, pre)
  copy(button, () => pre.textContent, 'Code copied')
}
installFilter(document.querySelector('article'))
function reveal() {
  const el = document.getElementById(decodeURIComponent(location.hash.slice(1)))
  if (!el) return
  for (let box = el.closest('details'); box; box = box.parentElement.closest('details')) box.open = true
  el.scrollIntoView()
}
window.addEventListener('hashchange', reveal)
const viewer = document.getElementById('interactive-model')
if (viewer) {
  // Keep the initial fragment aligned while lazy content above it changes size.
  const fragment = location.hash
  const below = document.getElementById(decodeURIComponent(fragment.slice(1)))
  if (below && viewer.compareDocumentPosition(below) & Node.DOCUMENT_POSITION_FOLLOWING) {
    const tracker = new ResizeObserver(() => {
      if (location.hash === fragment) reveal()
    })
    tracker.observe(viewer)
    const events = ['wheel', 'pointerdown', 'keydown', 'touchstart', 'hashchange']
    function stop() {
      tracker.disconnect()
      for (const event of events) window.removeEventListener(event, stop)
    }
    for (const event of events) window.addEventListener(event, stop, { passive: true })
  }

  import('./Explorer.jsx')
    .then(({ Explorer }) => {
      createRoot(viewer).render(
        <Explorer
          stage={viewer.dataset.stage}
          base={base}
          privateSite={!!document.querySelector('article img[src*="/assets/ct-"]')}
        />,
      )
    })
    .catch(() => {
      viewer.textContent = 'Cannot load the interactive model. Use the diagrams and notebooks below.'
    })
}
if (location.hash) requestAnimationFrame(reveal)
