import React, { useState, useRef, useEffect } from 'react'
import { createPortal } from 'react-dom'
import { Menu, X, Search, Sun, Moon, ArrowUpRight, FileText, ArrowRight } from 'lucide-react'
import { rank } from './search.mjs'
import { trapModalFocus } from './modalFocus.js'
export function Logo({ base }) {
  return (
    <a className="brand" href={base}>
      <svg viewBox="0 0 36 36" width="34" height="34" aria-hidden="true">
        {[0, 7, 14].map((s, i) => (
          <path
            key={i}
            fill={['#15b8a5', '#009888', '#087468'][i]}
            transform={'translate(0 ' + s + ')'}
            d="M1 10 13 3Q17 1 21 3L35 9 23 16Q19 18 15 16Z"
          />
        ))}
      </svg>
      Sprezzatura
    </a>
  )
}
export function IconButton({ icon: Icon, label, active, ...props }) {
  return (
    <button
      type="button"
      className={'icon ' + (active ? 'active' : '')}
      title={label}
      aria-label={label}
      {...props}
    >
      <Icon size={17} aria-hidden="true" />
    </button>
  )
}

let index
function Find({ base, close, trigger }) {
  const [term, set] = useState('')
  const [entries, update] = useState(index),
    [error, fail] = useState(false)
  const dialog = useRef()
  const closed = useRef(false)
  function finish(restoreFocus = true) {
    if (closed.current) return
    closed.current = true
    if (dialog.current?.open) dialog.current.close()
    if (
      restoreFocus &&
      trigger &&
      trigger.isConnected &&
      typeof trigger.focus === 'function' &&
      trigger.getClientRects().length > 0
    ) {
      trigger.focus()
    }
    close()
  }
  useEffect(() => {
    dialog.current.showModal()
    if (!index)
      fetch(base + 'assets/search.json')
        .then((r) => {
          if (!r.ok) throw Error()
          return r.json()
        })
        .then((items) => update((index = items)))
        .catch(() => fail(true))
  }, [base])
  const links = rank(entries || [], term).map(({ name, url, info }) => [name, base + url, info])
  const status = !error && !links.length ? (!entries ? 'Loading…' : 'No matches. Try a different term.') : ''
  return (
    <dialog
      ref={dialog}
      onClose={() => finish(true)}
      onClick={(e) => {
        if (e.target === dialog.current) finish(true)
      }}
      aria-label="Search documentation"
    >
      <div className="finder">
        <div className="finder-head">
          <label htmlFor="docs-search-input">
            <Search size={20} aria-hidden="true" />
            <span className="sr-only">Search documentation</span>
          </label>
          <input
            id="docs-search-input"
            placeholder="Search the documentation…"
            autoFocus
            value={term}
            onChange={(e) => set(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && links.length) {
                finish(false)
                location.href = links[0][1]
              }
            }}
          />
          <IconButton icon={X} label="Close search" onClick={() => finish(true)} />
        </div>
        <div className="finder-results">
          {links.map(([name, href, info]) => (
            <a key={href} href={href} onClick={() => finish(false)}>
              <FileText size={16} aria-hidden="true" />
              <span>
                {name}
                <small>{info}</small>
              </span>
              <ArrowRight size={16} aria-hidden="true" />
            </a>
          ))}
          <p className="finder-status" role="status" aria-live="polite">
            {status}
          </p>
          {error && (
            <p className="finder-error" role="alert">
              Search is unavailable. Use the navigation.
            </p>
          )}
        </div>
      </div>
    </dialog>
  )
}

export function Header({ base, section }) {
  const [menu, toggle] = useState(false),
    [dark, theme] = useState(true),
    [search, find] = useState(false)
  const menuBtn = useRef(null)
  const searchTrigger = useRef(null)
  function openSearch() {
    if (document.querySelector('.viewer.large')) return
    searchTrigger.current = document.activeElement
    toggle(false)
    find(true)
  }
  useEffect(() => {
    const key = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        openSearch()
      }
    }
    const closeNav = () => toggle(false)
    window.addEventListener('keydown', key)
    window.addEventListener('docs:close-nav', closeNav)
    theme(document.documentElement.dataset.theme === 'dark')
    return () => {
      window.removeEventListener('keydown', key)
      window.removeEventListener('docs:close-nav', closeNav)
    }
  }, [])
  useEffect(() => {
    const sidebar = document.querySelector('.sidebar')
    if (!sidebar) return
    const mobile = window.matchMedia('(max-width: 840px)')
    if (!menu || !mobile.matches) {
      sidebar.classList.remove('open')
      sidebar.removeAttribute('role')
      sidebar.removeAttribute('aria-modal')
      sidebar.removeAttribute('aria-label')
      return
    }
    sidebar.classList.add('open')
    sidebar.setAttribute('role', 'dialog')
    sidebar.setAttribute('aria-modal', 'true')
    sidebar.setAttribute('aria-label', 'Navigation')
    const release = trapModalFocus(sidebar, {
      onClose: () => toggle(false),
      returnFocusTo: menuBtn.current,
      exclude: ['.scrim'],
    })
    const onMediaChange = (e) => {
      if (!e.matches) {
        release({ restoreFocus: false })
        toggle(false)
      }
    }
    mobile.addEventListener('change', onMediaChange)
    return () => {
      mobile.removeEventListener('change', onMediaChange)
      sidebar.classList.remove('open')
      sidebar.removeAttribute('role')
      sidebar.removeAttribute('aria-modal')
      sidebar.removeAttribute('aria-label')
      release()
    }
  }, [menu])
  function switchTheme() {
    const name = dark ? 'light' : 'dark'
    document.documentElement.dataset.theme = name
    theme(!dark)
    try {
      localStorage.spzTheme = name
    } catch {}
  }
  const isDocs = section !== 'Reference' && section !== 'Notebooks'
  const isRef = section === 'Reference'
  const isNotebooks = section === 'Notebooks'
  return (
    <>
      <div className="bar">
        <button
          type="button"
          ref={menuBtn}
          className="menubtn"
          aria-label="Navigation"
          aria-controls="navigation"
          aria-expanded={menu}
          onClick={() => toggle((value) => !value)}
        >
          <Menu size={20} aria-hidden="true" />
        </button>
        <Logo base={base} />
        <nav aria-label="Main">
          <a href={base} className={isDocs ? 'current' : ''} aria-current={isDocs ? 'page' : undefined}>
            Documentation
          </a>
          <a href={base + 'ref/'} className={isRef ? 'current' : ''} aria-current={isRef ? 'page' : undefined}>
            API Reference
          </a>
          <a
            href={base + 'notebooks/'}
            className={isNotebooks ? 'current' : ''}
            aria-current={isNotebooks ? 'page' : undefined}
          >
            Notebooks
            <ArrowUpRight size={13} aria-hidden="true" />
          </a>
        </nav>
        <button type="button" className="find" onClick={openSearch} aria-label="Search docs">
          <Search size={16} aria-hidden="true" />
          <span>Search docs…</span>
          <kbd aria-hidden="true">⌘ K</kbd>
        </button>
        <a
          className="github"
          aria-label="Sprezzatura on GitHub"
          href="https://github.com/LimeGS/sprezzatura"
        >
          <svg width="20" height="20" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true">
            <path d="M12 .7a11.6 11.6 0 0 0-3.67 22.61c.58.1.8-.25.8-.56v-2.2c-3.24.71-3.92-1.38-3.92-1.38-.53-1.35-1.29-1.7-1.29-1.7-1.05-.73.08-.72.08-.72 1.17.09 1.78 1.21 1.78 1.21 1.03 1.79 2.72 1.27 3.39.97.1-.76.4-1.27.73-1.56-2.59-.29-5.31-1.29-5.31-5.74 0-1.27.46-2.31 1.2-3.12-.12-.3-.52-1.47.12-3.07 0 0 .97-.31 3.2 1.19a11.3 11.3 0 0 1 5.8 0c2.22-1.5 3.2-1.19 3.2-1.19.64 1.6.24 2.77.12 3.07.75.81 1.2 1.85 1.2 3.12 0 4.46-2.73 5.45-5.32 5.74.42.36.8 1.07.8 2.16v3.22c0 .31.21.67.8.56A11.6 11.6 0 0 0 12 .7Z" />
          </svg>
        </a>
        <IconButton
          label={dark ? 'Light mode' : 'Dark mode'}
          icon={dark ? Sun : Moon}
          onClick={() => switchTheme()}
        />
      </div>
      {menu && createPortal(<div className="scrim" aria-hidden="true" onClick={() => toggle(false)} />, document.body)}
      {search && <Find base={base} trigger={searchTrigger.current} close={() => find(false)} />}
    </>
  )
}
