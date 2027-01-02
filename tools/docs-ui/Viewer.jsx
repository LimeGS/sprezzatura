import React, { useState, useRef, useEffect } from 'react'
import {
  Play,
  Pause,
  Grid3X3,
  Minimize,
  Maximize,
  RotateCcw,
  Plus,
  Minus,
  Mouse,
  ChevronUp,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react'
import { IconButton } from './Header.jsx'
import { createSurface } from './surface.js'
import { trapModalFocus } from './modalFocus.js'
const colors = ['#ff909e', '#63e6a6', '#80b6ff']
export default function Viewer({ mode, measured }) {
  const host = useRef(),
    engine = useRef(),
    viewer = useRef(),
    expandBtn = useRef()
  const [position, set] = useState(mode === 'fail' ? 100 : 0),
    [playing, play] = useState(false),
    [wire, grid] = useState(false),
    [big, expand] = useState(false),
    [error, fail] = useState('')
  useEffect(() => {
    engine.current = createSurface(host.current, mode, fail, measured)
    return () => engine.current.dispose()
  }, [])
  useEffect(() => {
    engine.current.morph(position / 100)
  }, [position])
  useEffect(() => {
    if (!playing) return
    const start = performance.now(),
      from = position === 100 ? 0 : position
    let frame
    const tick = (now) => {
      const v = Math.min(100, from + (now - start) / 38)
      set(v)
      if (v < 100) frame = requestAnimationFrame(tick)
      else play(false)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [playing])
  useEffect(() => {
    if (!big) return
    document.body.style.overflow = 'hidden'
    const release = trapModalFocus(viewer.current, {
      onClose: () => expand(false),
      returnFocusTo: expandBtn.current,
    })
    return () => {
      release()
      document.body.style.overflow = ''
    }
  }, [big])
  return (
    <div
      ref={viewer}
      className={'viewer ' + (big ? 'large' : '')}
      role={big ? 'dialog' : undefined}
      aria-modal={big ? 'true' : undefined}
      aria-label={big ? 'Full-screen 3D viewer' : undefined}
    >
      <div className="viewport">
        <div ref={host} className="host">
          {error && <p role="alert">{error}</p>}
        </div>
        <div className="chip">
          <i />
          {!measured
            ? mode === 'fail'
              ? 'Synthetic · U × 2'
              : 'Synthetic mesh'
            : mode === 'fail'
              ? 'PHerc0139 · U × 2'
              : 'PHerc0139 · w035'}
        </div>
        <div className="tools">
          <IconButton
            icon={Grid3X3}
            label="Wireframe"
            active={wire}
            aria-pressed={wire}
            onClick={() => {
              engine.current.wire(!wire)
              grid(!wire)
            }}
          />
          <IconButton
            icon={RotateCcw}
            label="Reset view"
            onClick={() => {
              play(false)
              set(mode === 'fail' ? 100 : 0)
              grid(false)
              engine.current.wire(false)
              engine.current.reset()
            }}
          />
          <IconButton
            ref={expandBtn}
            label={big ? 'Exit full screen' : 'Full screen'}
            icon={big ? Minimize : Maximize}
            onClick={() => expand(!big)}
          />
        </div>
        <div className="zoom">
          <IconButton icon={Plus} label="Zoom in" onClick={() => engine.current.zoom(1.2)} />
          <IconButton icon={Minus} label="Zoom out" onClick={() => engine.current.zoom(1 / 1.2)} />
        </div>
        <div className="rotate" role="group" aria-label="Rotate 3D view">
          <IconButton
            icon={ChevronUp}
            label="Tilt up"
            data-dir="up"
            onClick={() => engine.current.rotate(0, -0.25)}
          />
          <IconButton
            icon={ChevronLeft}
            label="Rotate left"
            data-dir="left"
            onClick={() => engine.current.rotate(-0.25, 0)}
          />
          <IconButton
            icon={ChevronRight}
            label="Rotate right"
            data-dir="right"
            onClick={() => engine.current.rotate(0.25, 0)}
          />
          <IconButton
            icon={ChevronDown}
            label="Tilt down"
            data-dir="down"
            onClick={() => engine.current.rotate(0, 0.25)}
          />
        </div>
        <svg className="triad" viewBox="0 0 72 72" aria-hidden="true">
          {colors.map((color, i) => (
            <g key={i}>
              <line x1="36" y1="36" strokeWidth="1.8" stroke={color} />
              <text fill={color} fontSize="10" fontWeight={600} textAnchor="middle">
                {'XYZ'[i]}
              </text>
            </g>
          ))}
          <circle cx="36" cy="36" r="2.4" fill="white" />
        </svg>
        <div className="hint">
          <Mouse size={14} aria-hidden="true" /> Drag, buttons, or arrow keys to rotate<span>·</span> Scroll to zoom
        </div>
      </div>
      <div className="timeline">
        <button
          className="play"
          aria-label={playing ? 'Pause animation' : 'Play flattening'}
          onClick={() => {
            if (!playing) engine.current.reset()
            play(!playing)
          }}
        >
          {playing ? <Pause size={14} fill="currentColor" /> : <Play size={14} fill="currentColor" />}
        </button>
        <span>3D mesh</span>
        <input
          aria-label="Flattening progress"
          type="range"
          min="0"
          max="100"
          step="1"
          value={Math.round(position)}
          onChange={(e) => {
            play(false)
            set(+e.target.value)
          }}
          style={{ '--value': position + '%' }}
        />
        <span>2D chart</span>
        <output>{Math.round(position)}%</output>
      </div>
    </div>
  )
}
