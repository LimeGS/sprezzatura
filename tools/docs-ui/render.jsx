import React from 'react'
import { renderToStaticMarkup, renderToString } from 'react-dom/server'
import {
  BookOpen,
  NotebookText,
  ChevronDown,
  ChevronRight,
  ArrowUpRight,
  ArrowRight,
  ArrowLeft,
  House,
  Rocket,
  Terminal,
  Layers,
  AlignLeft,
  Copy,
  CodeXml,
  X,
} from 'lucide-react'
import { Logo, Header } from './Header.jsx'
import { stages, number } from './catalog.mjs'

function Group({ name, children, open = false }) {
  return (
    <details className="sidegroup" open={open}>
      <summary>
        {name}
        <ChevronDown size={14} />
      </summary>
      {children}
    </details>
  )
}
function Side({ base, page, tree }) {
  const href = (url) => base + url
  const current = (url) => (page.url === url ? 'page' : undefined)
  function link(item) {
    if (item.children)
      return (
        <Group key={item.name} name={item.name} open={page.trail.includes(item.name)}>
          {item.children.map(link)}
        </Group>
      )
    return (
      <a href={href(item.url)} key={item.url} aria-current={current(item.url)}>
        {item.name}
      </a>
    )
  }
  const group = page.trail[0]
  const focus = tree.find((t) => t.name === group)
  const guides = tree.map((t) => ({ url: t.children[0].url, name: t.name }))
  return (
    <div className="sidebar" id="navigation">
      <nav aria-label="Documentation">
        <div className="mobilehead">
          <Logo base={base} />
          <button type="button" aria-label="Close navigation">
            <X size={19} aria-hidden="true" />
          </button>
        </div>
        {group === 'Pipeline' || !page.url ? (
          <>
            <Group name="Getting started" open>
              <a href={href('getting-started/')}>
                <House size={17} />
                Introduction
              </a>
              <a href={href('tutorials/quick-start/')}>
                <Rocket size={17} />
                Quickstart
              </a>
              <a href={href('tutorials/native-workflow/')}>
                <Terminal size={17} />
                Native workflow
              </a>
            </Group>
            <Group name="Pipeline stages" open>
              <div className="stages">
                {Object.entries(stages).map(([id, name]) => {
                  const u = 'pipeline/' + id + '/'
                  return (
                    <a href={href(u)} key={id} aria-current={current(u)}>
                      <span>{number(id)}</span>
                      {name}
                      {page.stage === id && <ChevronRight className="end" size={15} />}
                    </a>
                  )
                })}
              </div>
            </Group>
            {page.url.startsWith('notebooks/') &&
              link(focus.children.find((t) => t.name === 'Notebooks'))}
          </>
        ) : (
          focus && (
            <Group name={focus.name} open>
              {focus.children.map(link)}
            </Group>
          )
        )}
        <Group name="Resources" open>
          <a href={href('notebooks/')}>
            <NotebookText size={17} />
            Notebooks
          </a>
          <a href={href('ref/sdk/')}>
            <CodeXml size={17} />
            SDK reference
          </a>
          <a href={href('glossary/')}>
            <BookOpen size={17} />
            Glossary
          </a>
          <a href="https://github.com/LimeGS/sprezzatura">
            <svg width="17" height="17" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true">
              <path d="M12 .7a11.6 11.6 0 0 0-3.67 22.61c.58.1.8-.25.8-.56v-2.2c-3.24.71-3.92-1.38-3.92-1.38-.53-1.35-1.29-1.7-1.29-1.7-1.05-.73.08-.72.08-.72 1.17.09 1.78 1.21 1.78 1.21 1.03 1.79 2.72 1.27 3.39.97.1-.76.4-1.27.73-1.56-2.59-.29-5.31-1.29-5.31-5.74 0-1.27.46-2.31 1.2-3.12-.12-.3-.52-1.47.12-3.07 0 0 .97-.31 3.2 1.19a11.3 11.3 0 0 1 5.8 0c2.22-1.5 3.2-1.19 3.2-1.19.64 1.6.24 2.77.12 3.07.75.81 1.2 1.85 1.2 3.12 0 4.46-2.73 5.45-5.32 5.74.42.36.8 1.07.8 2.16v3.22c0 .31.21.67.8.56A11.6 11.6 0 0 0 12 .7Z" />
            </svg>
            GitHub
            <ArrowUpRight className="end" size={14} />
          </a>
        </Group>
        <Group name="All manuals" open={!page.url}>
          {guides.map(link)}
        </Group>
      </nav>
    </div>
  )
}
function Contents({ page, base, items }) {
  const stage = page.stage
  return (
    <aside>
      <details className="toc-disclosure" open>
        <summary>
          <AlignLeft size={16} />
          On this page
          <ChevronDown className="toc-chevron" size={14} />
        </summary>
        <nav aria-label="On this page">
          {items.map(({ id, title }, i) => (
            <a href={'#' + id} key={id} aria-current={!i ? 'location' : undefined}>
              {title}
            </a>
          ))}
        </nav>
      </details>
      {stage && (
        <div className="more">
          <a data-notebook={stage} className="primary" href={base + 'notebooks/real-ct/#' + stage}>
            <NotebookText size={16} />
            Open notebook
            <ArrowUpRight size={15} />
          </a>
          <a href={base + 'notebooks/#replay-a-real-crop'}>
            <BookOpen size={15} />
            Notebook setup
            <ArrowUpRight size={14} />
          </a>
        </div>
      )}
    </aside>
  )
}
export function render({ page, tree, script, style, previous, next }) {
  const missing = page.url === '404.html'
  const base = missing ? '/sprezzatura/' : '../'.repeat(page.url.split('/').length - 1) || './'
  const { stage } = page
  const headerProps = {
    base,
    section: page.trail.includes('Notebooks') ? 'Notebooks' : page.trail[0] || '',
  }
  const intro = { id: 'portal-top', title: 'Overview' }
  const toc = [intro]
  let html = page.html
  if (stage) {
    // Preserve the original article, its fragment targets and the static diagrams.
    const split = html.indexOf('<h2 ')
    if (split < 0) throw Error('Missing stage sections ' + page.source)
    const title = html
      .slice(0, split)
      .replace(/(<h1 [^>]*>)[^<]+/, (_, tag) => tag + stages[stage])
      .replace('<p>', '<p class="lead">')
    const model =
      '<section id="interactive-model" data-stage="' +
      stage +
      '"><noscript>Enable JavaScript for the interactive model. The diagrams and notebooks are available below.</noscript></section>'
    html = title + model + html.slice(split)
    toc.push({ id: 'interactive-model', title: 'Interactive model' })
  }
  toc.push(...page.toc.filter((t) => t.depth === 2 || (stage && t.id === 'real-ct-example')))
  const group = tree.find((t) => t.name === page.trail[0])
  const section = stage ? 'Stage ' + number(stage) : page.trail.slice(1).join(' / ') || page.title
  const header = renderToString(<Header {...headerProps} />)
  const body = renderToStaticMarkup(
    <>
      <a className="skip" href="#portal-top">
        Skip to content
      </a>
      <noscript>
        <style>
          {
            '.copy,.find,.icon,.menubtn{display:none!important}@media(max-width:840px){.sidebar{display:block;position:static;height:auto;max-height:14rem}}'
          }
        </style>
      </noscript>
      <header
        data-section={headerProps.section}
        data-base={base}
        dangerouslySetInnerHTML={{ __html: header }}
      />
      <div className="shell">
        <Side base={base} page={page} tree={tree} />
        <Contents base={base} page={page} items={toc} />
        <main id="portal-top" tabIndex={-1}>
          <div className="crumb">
            <a href={base + (group?.children[0].url || '')}>
              <Layers size={15} />
              {group?.name || 'Docs'}
            </a>
            <ChevronRight size={14} />
            <span>{section}</span>
            <button type="button" className="copy">
              <Copy size={14} aria-hidden="true" />
              Copy link
            </button>
          </div>
          <article dangerouslySetInnerHTML={{ __html: html }} />
          <footer>
            {previous && (
              <a href={base + previous.url}>
                <ArrowLeft size={16} />
                {previous.name}
              </a>
            )}
            {next && (
              <a href={base + next.url}>
                {next.name}
                <ArrowRight size={16} />
              </a>
            )}
          </footer>
        </main>
      </div>
    </>,
  )
  const title = renderToStaticMarkup(<title>{page.title + ' · Sprezzatura'}</title>)
  return (
    '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">' +
    title +
    '<link data-portal-style rel="stylesheet" href="' +
    base +
    style +
    '"><script>try{document.documentElement.dataset.theme=localStorage.spzTheme==="light"?"light":"dark"}catch{document.documentElement.dataset.theme="dark"}</script></head><body>' +
    body +
    '<script type="module" src="' +
    base +
    script +
    '"></script><script defer src="' +
    base +
    'assets/portal.js"></script></body></html>'
  )
}
