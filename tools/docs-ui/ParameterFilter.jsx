import React, { useState } from "react";
import { Search } from "lucide-react";
import { createRoot } from "react-dom/client";

function Filter({ rows }) {
  const [count, setCount] = useState(rows.length);
  function update(value) {
    const words = value.trim().toLowerCase().split(/\s+/);
    let matches = 0;
    for (const { row, text } of rows) {
      row.hidden = !words.every((word) => text.includes(word));
      if (!row.hidden) matches++;
    }
    setCount(matches);
  }
  return (
    <label className="parameter-filter">
      <Search size={17} aria-hidden="true" />
      <input
        type="search"
        aria-label="Filter reference"
        placeholder="Filter names, values or guidance"
        onInput={(event) => update(event.target.value)}
      />
      <output aria-live="polite">
        {count} / {rows.length}
      </output>
    </label>
  );
}

// Enhance static reference tables. Keep every value available without JavaScript.
export function installFilter(article) {
  const rows = [];
  let first;
  for (const table of article.querySelectorAll("table")) {
    const headers = Array.from(table.tHead?.rows[0]?.cells ?? [], (cell) => cell.textContent.trim());
    if (!(
      headers[0] === "Parameter" ||
      (headers[0] === "Command" && headers[1] === "Step") ||
      (headers[0] === "Name" && headers[1] === "Values and default")
    ))
      continue;
    first ??= table;
    table.classList.add("reference-table");
    for (const row of table.tBodies[0].rows) {
      const text = Array.from(row.cells, (cell, i) => {
        cell.dataset.title = headers[i];
        return cell.textContent.toLowerCase();
      }).join(" ");
      rows.push({ row, text });
    }
  }
  if (!first || rows.length < 6) return;
  const mount = document.createElement("div");
  mount.className = "reference-tools";
  first.before(mount);
  createRoot(mount).render(<Filter rows={rows} />);
}
