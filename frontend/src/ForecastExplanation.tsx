import { useEffect, useId, useRef, useState } from "react";
import { Info, X } from "lucide-react";

export type ForecastExplanationProps = {
  pageKey: string;
  periodLabel?: string;
  period?: string | null;
  model?: string | null;
  status?: string;
  whatGoesIn: string[];
  howItWorks: string[];
  howToRead: string[];
  limitations: string[];
  technicalDetails?: string[];
};

function BulletList({ items }: { items: string[] }) {
  return <ul className="mt-1 list-disc space-y-1 pl-4">
    {items.map(item => <li key={item}>{item}</li>)}
  </ul>;
}

export default function ForecastExplanation({
  pageKey,
  periodLabel = "Forecast period",
  period,
  model,
  status,
  whatGoesIn,
  howItWorks,
  howToRead,
  limitations,
  technicalDetails = [],
}: ForecastExplanationProps) {
  const [open, setOpen] = useState(false);
  const trigger = useRef<HTMLButtonElement>(null);
  const initializedKey = useRef<string | null>(null);
  const panelId = `forecast-explanation-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const storageKey = `forecast-explanation-seen:${pageKey}`;

  useEffect(() => {
    if (initializedKey.current === storageKey) return;
    initializedKey.current = storageKey;
    let seen = false;
    try {
      seen = window.localStorage.getItem(storageKey) === "true";
      if (!seen) {
        window.localStorage.setItem(storageKey, "true");
      }
    } catch {
      seen = false;
    }
    setOpen(!seen);
  }, [storageKey]);

  function dismiss() {
    setOpen(false);
  }

  return <div className="relative inline-flex" onKeyDown={event => {
    if (event.key === "Escape" && open) {
      event.preventDefault();
      dismiss();
      trigger.current?.focus();
    }
  }}>
    <button ref={trigger} type="button"
      className="btn inline-flex items-center gap-1.5 bg-white px-2.5 py-1.5 text-[11px] font-black"
      aria-controls={panelId} aria-expanded={open}
      onClick={() => open ? dismiss() : setOpen(true)}>
      <Info size={14} aria-hidden="true"/>
      How this forecast works
    </button>
    <section id={panelId} role="region" aria-label="Forecast explanation"
      hidden={!open}
      className="absolute right-0 top-full z-50 mt-2 max-h-[70vh] w-[min(92vw,28rem)] overflow-y-auto border-2 border-ink bg-paper p-4 text-xs shadow-brutal-sm">
      <div className="flex items-start justify-between gap-3">
        <h3 className="text-sm font-black">How this forecast works</h3>
        <button type="button" className="btn shrink-0 bg-white p-1"
          aria-label="Close forecast explanation" onClick={dismiss}>
          <X size={14} aria-hidden="true"/>
        </button>
      </div>
      <dl className="mt-3 grid gap-2 border-b border-neutral-300 pb-3">
        <div><dt className="font-black">{periodLabel}</dt>
          <dd>{period || "Not provided by this page's API."}</dd></div>
        <div><dt className="font-black">Model or method</dt>
          <dd>{model || "Not provided by this page's API."}</dd></div>
        {status && <div><dt className="font-black">Data status</dt><dd>{status}</dd></div>}
      </dl>
      <div className="mt-3 space-y-3">
        <section><h4 className="font-black">What goes in</h4><BulletList items={whatGoesIn}/></section>
        <section><h4 className="font-black">How it works</h4><BulletList items={howItWorks}/></section>
        <section><h4 className="font-black">How to read this forecast</h4><BulletList items={howToRead}/></section>
        <section><h4 className="font-black">Limitations</h4><BulletList items={limitations}/></section>
        {technicalDetails.length > 0 && <details>
          <summary className="cursor-pointer font-black">More technical details</summary>
          <BulletList items={technicalDetails}/>
        </details>}
      </div>
    </section>
  </div>;
}
