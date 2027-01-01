import React from "react";

export function Range({ label, min, max, step = 1, value, set, display }) {
  return (
    <label className="lab-range">
      <span>{label}</span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-label={label}
        aria-valuetext={String(display ?? value)}
        onChange={(event) => set(Number(event.target.value))}
      />
      <output>{display ?? value}</output>
    </label>
  );
}

export function Result({ children, summary, note }) {
  return (
    <div className="lab-result">
      {children}
      <div className="lab-summary" aria-live="polite">
        {summary}
      </div>
      <div className="lab-note">{note}</div>
    </div>
  );
}

export const fmt = (n, digits = 3) => Number(n.toFixed(digits)).toString();
