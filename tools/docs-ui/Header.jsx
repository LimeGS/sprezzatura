import React, { useState, useRef, useEffect } from 'react'
import { Menu, X, Search, Sun, Moon, ArrowUpRight, FileText, ArrowRight } from 'lucide-react'
import { rank } from './search.mjs'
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
    <button className={'icon ' + (active ? 'active' : '')} title={label} aria-label={label} {...props}>
      <Icon size={17} />
    </button>
  )
}

let index
function Find({ base, close }) {
  const [term, set] = useState('')
  const [entries, update] = useState(index),
    [error, fail] = useState(false)
  const dialog = useRef()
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
  return (
    <dialog
      ref={dialog}
      onClose={close}
      onClick={(e) => {
        if (e.target === dialog.current) close()
      }}
      aria-label="Search documentation"
    >
      <div className="finder">
        <label>
          <Search size={20} />
          <input
            placeholder="Search the documentation…"
            autoFocus
            value={term}
            onChange={(e) => set(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && links.length) {
                close()
                location.href = links[0][1]
              }
            }}
          />
          <IconButton icon={X} label="Close search" onClick={close} />
        </label>
        <div>
          {links.map(([name, href, info]) => (
            <a key={href} href={href} onClick={close}>
              <FileText size={16} />
              <span>
                {name}
                <small>{info}</small>
              </span>
              <ArrowRight size={16} />
            </a>
          ))}
          {!links.length && (
            <p>
              {error
                ? 'Search is unavailable. Use the navigation.'
                : !entries
                  ? 'Loading…'
                  : 'No matches. Try a different term.'}
            </p>
          )}
        </div>
      </div>
    </dialog>
  )
}

export function Header({ base, section }) {
  const [menu, toggle] = useState(false),
    [dark, theme] = useState(false),
    [search, find] = useState(false)
  useEffect(() => {
    const key = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        find(true)
      }
      if (e.key === 'Escape') toggle(false)
    }
    window.addEventListener('keydown', key)
    theme(document.documentElement.dataset.theme === 'dark')
    return () => window.removeEventListener('keydown', key)
  }, [])
  useEffect(() => {
    document.querySelector('.sidebar').classList.toggle('open', menu)
  }, [menu])
  function switchTheme() {
    const name = dark ? 'light' : 'dark'
    document.documentElement.dataset.theme = name
    theme(!dark)
    try {
      localStorage.spzTheme = name
    } catch {}
  }
  return (
    <>
      <div className="bar">
        <button
          className="menubtn"
          aria-label="Navigation"
          aria-expanded={menu}
          onClick={() => toggle((value) => !value)}
        >
          <Menu size={20} />
        </button>
        <Logo base={base} />
        <nav aria-label="Main">
          <a href={base} className={section !== 'Reference' && section !== 'Notebooks' ? 'current' : ''}>
            Documentation
          </a>
          <a href={base + 'ref/'} className={section === 'Reference' ? 'current' : ''}>
            API Reference
          </a>
          <a href={base + 'notebooks/'} className={section === 'Notebooks' ? 'current' : ''}>
            Notebooks
            <ArrowUpRight size={13} />
          </a>
        </nav>
        <button className="find" onClick={() => find(true)} aria-label="Search documentation">
          <Search size={16} />
          <span>Search docs…</span>
          <kbd>⌘ K</kbd>
        </button>
        <a
          className="github"
          aria-label="Sprezzatura on GitHub"
          href="https://github.com/LimeGS/sprezzatura"
        >
          <svg width="20" height="20" fill="currentColor" viewBox="0 0 24 24">
            <path d="M12 .7a11.6 11.6 0 0 0-3.67 22.61c.58.1.8-.25.8-.56v-2.2c-3.24.71-3.92-1.38-3.92-1.38-.53-1.35-1.29-1.7-1.29-1.7-1.05-.73.08-.72.08-.72 1.17.09 1.78 1.21 1.78 1.21 1.03 1.79 2.72 1.27 3.39.97.1-.76.4-1.27.73-1.56-2.59-.29-5.31-1.29-5.31-5.74 0-1.27.46-2.31 1.2-3.12-.12-.3-.52-1.47.12-3.07 0 0 .97-.31 3.2 1.19a11.3 11.3 0 0 1 5.8 0c2.22-1.5 3.2-1.19 3.2-1.19.64 1.6.24 2.77.12 3.07.75.81 1.2 1.85 1.2 3.12 0 4.46-2.73 5.45-5.32 5.74.42.36.8 1.07.8 2.16v3.22c0 .31.21.67.8.56A11.6 11.6 0 0 0 12 .7Z" />
          </svg>
        </a>
        <IconButton
          label={dark ? 'Light mode' : 'Dark mode'}
          icon={dark ? Sun : Moon}
          onClick={() => switchTheme()}
        />
      </div>
      {menu && <div className="scrim" onClick={() => toggle(false)} />}
      {search && <Find base={base} close={() => find(false)} />}
    </>
  )
}
