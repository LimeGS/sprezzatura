// Enhance the source table. Without JavaScript every route stays visible.
(() => {
  const host = document.getElementById("route-map");
  const table = host?.querySelector("table");
  if (!table) return;
  const rows = Array.from(table.tBodies[0].rows);
  const label = document.createElement("label");
  label.textContent = "Show routes for ";
  const select = document.createElement("select");
  select.add(new Option("All inputs", ""));
  rows.forEach((row, index) => {
    select.add(new Option(row.cells[0].textContent, String(index)));
  });
  function applyRoute() {
    rows.forEach((row, index) => {
      row.hidden = select.value !== "" && String(index) !== select.value;
    });
  }
  select.addEventListener("change", applyRoute);
  label.append(select);
  host.prepend(label);
  // Reveal indexed headings when a reader follows a fragment link.
  function revealHeading() {
    const target = document.getElementById(location.hash.slice(1));
    const parent = target?.closest("details");
    if (parent && !parent.open) {
      parent.open = true;
      target.scrollIntoView();
    }
  }
  window.addEventListener("hashchange", revealHeading);
  revealHeading();
})();

// Enlarge a quadrant without changing the position of the reader on the page.
// The full illustration and its text alternative also work without scripting.
document.querySelectorAll('article img[src*="/assets/pipeline/"]').forEach((image) => {
  const controls = document.createElement("div");
  controls.className = "diagram-views";
  controls.setAttribute("role", "group");
  controls.setAttribute("aria-label", "Diagram view");
  const frame = document.createElement("span");
  frame.className = "diagram-frame";
  image.before(frame);
  frame.append(image);
  frame.parentElement.before(controls);

  const views = ["All", "Input", "Method", "Expected", "Failure"];
  views.forEach((name, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = name;
    button.setAttribute("aria-pressed", String(index === 0));
    button.addEventListener("click", () => {
      for (const option of controls.children) {
        option.setAttribute("aria-pressed", String(option === button));
      }
      frame.dataset.view = name;
    });
    controls.append(button);
  });
});
