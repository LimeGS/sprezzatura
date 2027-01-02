import { useId, useRef, type KeyboardEvent, type ReactNode } from "react";

export interface ActivityTab {
  value: string;
  label: string;
  content: ReactNode | (() => ReactNode);
  contentClassName?: string;
}

export function ActivityInspector({
  tabs,
  value,
  onValueChange,
  ariaLabel = "Activity",
  headerExtra,
  subHeader,
  className = "",
}: {
  tabs: ActivityTab[];
  value: string;
  onValueChange: (value: string) => void;
  ariaLabel?: string;
  headerExtra?: ReactNode;
  subHeader?: ReactNode;
  className?: string;
}) {
  const baseId = useId();
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const activeTab = tabs.find((tab) => tab.value === value) ?? tabs[0];

  function handleTabKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    if (tabs.length === 0) return;
    let nextIndex = -1;
    if (event.key === "ArrowRight") nextIndex = (index + 1) % tabs.length;
    else if (event.key === "ArrowLeft") nextIndex = (index - 1 + tabs.length) % tabs.length;
    else if (event.key === "Home") nextIndex = 0;
    else if (event.key === "End") nextIndex = tabs.length - 1;
    if (nextIndex === -1) return;
    event.preventDefault();
    onValueChange(tabs[nextIndex].value);
    tabRefs.current[nextIndex]?.focus();
  }

  return (
    <section className={`min-w-0 overflow-hidden rounded-xl border border-border bg-card ${className}`}>
      <div className="flex flex-1 flex-col">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-4 py-3">
          <div role="tablist" aria-label={ariaLabel} className="flex flex-wrap items-center gap-1.5">
            {tabs.map((tab, index) => {
              const selected = activeTab?.value === tab.value;
              const tabId = `${baseId}-tab-${tab.value}`;
              const panelId = `${baseId}-panel-${tab.value}`;
              return (
                <button
                  key={tab.value}
                  ref={(el) => {
                    tabRefs.current[index] = el;
                  }}
                  id={tabId}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  aria-controls={panelId}
                  tabIndex={selected ? 0 : -1}
                  data-state={selected ? "active" : "inactive"}
                  onClick={() => onValueChange(tab.value)}
                  onKeyDown={(e) => handleTabKeyDown(e, index)}
                  className={
                    selected
                      ? "rounded-full bg-stone-100 px-3 py-1 text-sm font-medium text-stone-950 transition-colors"
                      : "rounded-full px-3 py-1 text-sm font-medium text-stone-300 transition-colors hover:bg-white/5 hover:text-stone-100"
                  }
                >
                  {tab.label}
                </button>
              );
            })}
          </div>
          {headerExtra ? <div className="flex flex-wrap items-center gap-2">{headerExtra}</div> : null}
        </div>
        {subHeader ? <div className="border-b border-border/60 px-4 py-2.5">{subHeader}</div> : null}
        {activeTab ? (
          <div
            id={`${baseId}-panel-${activeTab.value}`}
            role="tabpanel"
            aria-labelledby={`${baseId}-tab-${activeTab.value}`}
            className={`flex flex-1 flex-col p-4 ${activeTab.contentClassName ?? ""}`}
          >
            {typeof activeTab.content === "function" ? activeTab.content() : activeTab.content}
          </div>
        ) : null}
      </div>
    </section>
  );
}
