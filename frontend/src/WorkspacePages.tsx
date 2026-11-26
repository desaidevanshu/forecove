import { FormEvent, ReactNode, useEffect, useMemo, useState } from "react";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Legend, Line,
  LineChart, Pie, PieChart, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import api from "./api";
import ForecastExplanation from "./ForecastExplanation";

type PageName =
  | "Data Health"
  | "Demand Explorer"
  | "Anomaly Monitor"
  | "Macro Intelligence"
  | "Scenario Simulator"
  | "Procurement"
  | "Lifecycle"
  | "Forecast Confidence"
  | "Planner Assistant";

type DataRow = Record<string, unknown>;

type Resource<T> = {
  data: T | null;
  loading: boolean;
  error: string;
  refresh: () => void;
};

const COLORS = ["#eab308", "#84cc16", "#38bdf8", "#f97316", "#a3a3a3", "#0f172a"];

function errorText(error: unknown) {
  if (typeof error === "object" && error !== null && "response" in error) {
    const response = (error as { response?: { data?: { detail?: unknown } } }).response;
    if (typeof response?.data?.detail === "string") return response.data.detail;
  }
  if (error instanceof Error) return error.message;
  return "The request failed. Check the API and try again.";
}

function useResource<T>(path: string, params?: Record<string, string | number>): Resource<T> {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [version, setVersion] = useState(0);
  const paramsKey = JSON.stringify(params ?? {});

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    setData(null);
    api.get<T>(path, { params: JSON.parse(paramsKey) as Record<string, string | number> })
      .then(response => {
        if (active) setData(response.data);
      })
      .catch(reason => {
        if (active) {
          setData(null);
          setError(errorText(reason));
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [path, paramsKey, version]);

  return { data, loading, error, refresh: () => setVersion(current => current + 1) };
}

function Panel({ title, children, action }: {
  title: string;
  children: ReactNode;
  action?: React.ReactNode;
}) {
  return <section className="card min-w-0 p-4 md:p-5">
    <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
      <h2 className="text-lg font-black">{title}</h2>
      {action}
    </div>
    {children}
  </section>;
}

function ResourceNotice({ loading, error, empty, retry }: {
  loading?: boolean;
  error?: string;
  empty?: boolean;
  retry?: () => void;
}) {
  if (loading) return <p className="py-8 text-center text-sm font-bold" role="status">Loading live data…</p>;
  if (error) return <div className="border-2 border-ink bg-yellow p-4 text-sm" role="alert">
    <p className="font-bold">{error}</p>
    {retry && <button className="btn mt-3 bg-white px-3 py-1 text-xs font-black" onClick={retry}>RETRY</button>}
  </div>;
  if (empty) return <p className="py-8 text-center text-sm text-neutral-600">No records are available for this selection.</p>;
  return null;
}

function valueText(value: unknown) {
  if (value === null || value === undefined || value === "") return "—";
  if (typeof value === "number") return Number.isFinite(value) ? value.toLocaleString() : "—";
  if (typeof value === "boolean") return value ? "Yes" : "No";
  return String(value);
}

function DataTable({ rows, columns, emptyMessage }: {
  rows: DataRow[];
  columns: string[];
  emptyMessage?: string;
}) {
  if (!rows.length) return <p className="py-8 text-center text-sm text-neutral-600">
    {emptyMessage ?? "No records are available for this selection."}
  </p>;
  return <div className="max-h-[520px] overflow-auto">
    <table className="w-full min-w-[640px] text-left text-xs">
      <thead className="sticky top-0 bg-paper">
        <tr className="border-b-2 border-ink text-[10px] uppercase">
          {columns.map(column => <th className="p-2" key={column}>{column.replace(/_/g, " ")}</th>)}
        </tr>
      </thead>
      <tbody>{rows.map((row, index) => <tr key={`${index}-${String(row[columns[0]])}`}
        className="border-b border-neutral-200">
        {columns.map(column => <td className="max-w-[360px] p-2" key={column}>{valueText(row[column])}</td>)}
      </tr>)}</tbody>
    </table>
  </div>;
}

function flatten(value: unknown, prefix = "", result: DataRow = {}): DataRow {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    result[prefix || "value"] = value;
    return result;
  }
  for (const [key, child] of Object.entries(value)) {
    const path = prefix ? `${prefix}.${key}` : key;
    if (typeof child === "object" && child !== null && !Array.isArray(child)) {
      flatten(child, path, result);
    } else {
      result[path] = child;
    }
  }
  return result;
}

export function OverviewPage({ onNavigate }: { onNavigate: (page: string) => void }) {
  const overview = useResource<DataRow>("/overview");
  const timeline = useResource<DataRow[]>("/timeseries");
  const points = (timeline.data ?? []).filter(row =>
    typeof row.Date === "string" && (row.historical_demand != null || row.forecast_demand != null)
  );
  const forecastPoints = points.filter(row => row.forecast_demand != null);
  const firstForecastMonth = forecastPoints[0]?.Date;
  const lastForecastMonth = forecastPoints[forecastPoints.length - 1]?.Date;
  const forecastStart = typeof firstForecastMonth === "string" ? firstForecastMonth : undefined;
  const forecastEnd = typeof lastForecastMonth === "string" ? lastForecastMonth : undefined;
  const explanationPeriod = forecastStart && forecastEnd
    ? `${forecastStart}–${forecastEnd}` : null;
  const liveSeries = points.map(row => ({
    Date: row.Date,
    historical_demand: row.historical_demand,
    historical_revenue: row.historical_revenue,
    forecast_demand: row.forecast_demand,
    forecast_revenue: row.forecast_revenue,
  }));
  const hasForecast = Boolean(overview.data?.forecast_available);
  return <>
    {overview.error && <ResourceNotice error={overview.error} retry={overview.refresh}/>}
    <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
      <MetricCard label="Historical records" value={overview.data?.historical_rows} sub="Cleaned monthly observations" tone="yellow"/>
      <MetricCard label="Historical demand" value={overview.data?.historical_demand} sub="Observed and reconstructed units" tone="lime"/>
      <MetricCard label="SKU coverage" value={overview.data?.sku_count} sub="Distinct SKU identifiers" tone="sky"/>
      <MetricCard label="Forecast rows" value={overview.data?.forecast_rows} sub={hasForecast ? "Forecast artifact available" : "No forecast artifact available"}/>
    </div>
    <div className="mt-5 grid gap-5 xl:grid-cols-[1.7fr_1fr]">
      <Panel title="Demand timeline" action={<div className="flex flex-wrap items-center gap-2">
        <ForecastExplanation pageKey="overview"
          period={explanationPeriod}
          status={timeline.loading ? "Loading the saved forecast timeline."
            : timeline.error ? `Forecast timeline failed to load: ${timeline.error}`
              : forecastPoints.length ? `${forecastPoints.length} forecast months loaded.`
                : "No forecast rows were returned by the timeline API."}
          whatGoesIn={[
            "Historical monthly demand and reported revenue from the cleaned history.",
            "Monthly forecast quantities from the saved final-submission artifact.",
            "Forecast revenue estimates use each SKU-region's latest valid historical unit price.",
          ]}
          howItWorks={[
            "The API aggregates history and saved forecast rows by month.",
            "For revenue estimates, it multiplies forecast units by the latest valid price; it does not run a new model here.",
          ]}
          howToRead={[
            "The horizontal axis is month; demand is in units and revenue is on the separate right-hand axis.",
            "The shaded future range contains saved forecast values. Missing forecast revenue is omitted.",
          ]}
          limitations={[
            "This endpoint does not identify the model that produced the saved artifact or provide per-forecast features.",
            "Forecast revenue is an estimate based on historical price, not a quoted future price.",
            "Individual forecast confidence intervals are not provided here.",
          ]}
          technicalDetails={[
            "The /timeseries response exposes historical_demand, historical_revenue, forecast_demand, and forecast_revenue, but no model identifier.",
          ]}/>
        {points.length > 0 && !timeline.loading
          && <span className="border-2 border-ink bg-lime px-2 py-1 text-[10px] font-black">LIVE DATA</span>}
      </div>}>
        <p className="mb-3 text-xs text-neutral-500">Historical series and forecast artifacts</p>
        <ResourceNotice loading={timeline.loading} error={timeline.error} empty={!points.length} retry={timeline.refresh}/>
        {points.length > 0 && <div className="h-[320px] border-2 border-neutral-200 bg-white p-2"
          data-testid="overview-timeline" data-values={JSON.stringify(liveSeries)}>
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={liveSeries} margin={{ top: 8, right: 12, bottom: 4, left: 4 }}>
              <CartesianGrid stroke="#e5e5e5" strokeDasharray="3 3"/>
              <XAxis dataKey="Date" minTickGap={24}/>
              <YAxis tickFormatter={value => Number(value).toLocaleString()}/>
              <YAxis yAxisId="revenue" orientation="right" width={84}
                tickFormatter={value => Number(value).toLocaleString()}/>
              <Tooltip formatter={value => Number(value).toLocaleString(undefined, { maximumFractionDigits: 0 })}/>
              <Legend formatter={value => value.endsWith(" demand") ? `${value} (units)` : value}/>
              {forecastStart && forecastEnd && <ReferenceArea x1={forecastStart} x2={forecastEnd}
                fill="#d4d4d4" fillOpacity={0.28}/>}
              <Area type="monotone" dataKey="historical_demand"
                stroke="#111827" fill="#fde047" fillOpacity={0.65} name="Historical demand (units)"/>
              <Area type="monotone" dataKey="forecast_demand" stroke="#65a30d" fill="#bef264" name="Forecast demand" connectNulls/>
              <Area yAxisId="revenue" type="monotone" dataKey="historical_revenue"
                stroke="#2563eb" fill="#60a5fa" fillOpacity={0.18} name="Historical revenue (USD)"/>
              <Area yAxisId="revenue" type="monotone" dataKey="forecast_revenue"
                stroke="#a855f7" fill="#c084fc" fillOpacity={0.16}
                name="Forecast revenue estimate (USD)"/>
            </AreaChart>
          </ResponsiveContainer>
        </div>}
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-[10px] text-neutral-500">
          <span>Historical revenue uses reported Revenue_USD; forecast revenue uses each SKU-region's latest valid historical unit price.</span>
          <span>Missing price history is excluded from the estimate.</span>
        </div>
      </Panel>
      <Panel title="Pipeline status">
        <div className="space-y-3">
          {[
            ["Historical demand", Boolean(overview.data?.historical_rows)],
            ["Forecast artifact", hasForecast],
            ["Forecast timeline", points.some(row => row.forecast_demand != null)],
          ].map(([label, ready]) => <div key={String(label)} className="flex items-center justify-between border-b border-neutral-200 pb-3">
            <span className="text-sm font-semibold">{label}</span>
            <span className={`border-2 border-ink px-2 py-1 text-[10px] font-black ${ready ? "bg-lime" : "bg-yellow"}`}>{ready ? "AVAILABLE" : "PENDING"}</span>
          </div>)}
        </div>
        <div className="mt-5 flex flex-wrap gap-2">
          <button className="btn bg-sky px-3 py-2 text-xs font-black" onClick={() => onNavigate("Data Health")}>OPEN DATA HEALTH</button>
          <button className="btn bg-yellow px-3 py-2 text-xs font-black" onClick={() => onNavigate("Forecast & Accuracy")}>OPEN FORECASTS</button>
        </div>
      </Panel>
    </div>
    <div className="mt-5 grid gap-4 md:grid-cols-3">
      {[
        ["Data health", "Inspect profile and data quality results.", "Data Health", "bg-sky"],
        ["Demand explorer", "Search historical demand by SKU and region.", "Demand Explorer", "bg-lime"],
        ["Procurement", "Review top forecast demand by SKU.", "Procurement", "bg-yellow"],
      ].map(([title, description, page, tone]) => <button key={title}
        onClick={() => onNavigate(page)} className={`card p-4 text-left ${tone}`}>
        <h3 className="font-black">{title}</h3><p className="mt-1 text-xs">{description}</p>
        <span className="mt-3 inline-block text-[10px] font-black">OPEN WORKSPACE →</span>
      </button>)}
    </div>
  </>;
}

function MetricCard({ label, value, sub, tone = "white" }: {
  label: string;
  value: unknown;
  sub: string;
  tone?: string;
}) {
  const background = tone === "yellow" ? "bg-yellow" : tone === "lime" ? "bg-lime" : tone === "sky" ? "bg-sky" : "bg-white";
  return <div className={`card p-4 ${background}`}>
    <div className="text-[11px] font-black uppercase tracking-widest">{label}</div>
    <div className="mt-3 text-3xl font-black tracking-tight">{value == null ? "—" : valueText(value)}</div>
    <div className="mt-2 text-xs font-medium text-neutral-600">{sub}</div>
  </div>;
}

function DataHealthPage() {
  const resource = useResource<DataRow>("/data-health");
  const rows = resource.data ? Object.entries(flatten(resource.data)).map(([name, value]) => ({ name, value })) : [];
  return <Panel title="Data profile and quality">
    <ResourceNotice loading={resource.loading} error={resource.error} empty={!rows.length} retry={resource.refresh}/>
    {rows.length > 0 && <DataTable rows={rows} columns={["name", "value"]}/>}
    <p className="mt-3 text-xs text-neutral-500">This view reads the existing profiling report. If it is missing, run the project profiling stage; no health metrics are fabricated.</p>
  </Panel>;
}

function DemandExplorerPage() {
  const [form, setForm] = useState({ sku: "", region: "", family: "" });
  const [applied, setApplied] = useState({ sku: "", region: "", family: "" });
  const params = useMemo(() => ({
    limit: 20000,
    ...(applied.sku ? { sku: applied.sku } : {}),
    ...(applied.region ? { region: applied.region } : {}),
    ...(applied.family ? { family: applied.family } : {}),
  }), [applied]);
  const resource = useResource<DataRow[]>("/demand", params);
  const rows = resource.data ?? [];
  const monthly = useMemo(() => {
    const values = new Map<string, number>();
    for (const row of rows) {
      if (typeof row.Date !== "string" || typeof row.Demand_Observed !== "number") continue;
      values.set(row.Date, (values.get(row.Date) ?? 0) + row.Demand_Observed);
    }
    return Array.from(values, ([Date, demand]) => ({ Date, demand })).sort((a, b) => a.Date.localeCompare(b.Date));
  }, [rows]);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setApplied({ sku: form.sku.trim(), region: form.region.trim(), family: form.family.trim() });
  }

  return <div className="space-y-5">
    <Panel title="Filter historical demand">
      <form className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4" onSubmit={submit}>
        {[
          ["SKU ID", "sku"], ["Region", "region"], ["Product family", "family"],
        ].map(([label, key]) => <label className="text-xs font-black uppercase" key={key}>{label}
          <input className="mt-1 w-full border-2 border-ink bg-white p-2 text-sm"
            value={form[key as keyof typeof form]}
            onChange={event => setForm(current => ({ ...current, [key]: event.target.value }))}
            placeholder={`Filter by ${label.toLowerCase()}`}/>
        </label>)}
        <button className="btn mt-auto bg-yellow px-4 py-2 text-sm font-black" type="submit">SEARCH DEMAND</button>
      </form>
    </Panel>
    <Panel title="Monthly demand trend">
      <ResourceNotice loading={resource.loading} error={resource.error} empty={!rows.length} retry={resource.refresh}/>
      {monthly.length > 0 && <div className="h-[300px]">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={monthly}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="Date" minTickGap={24}/><YAxis/><Tooltip/>
            <Area type="monotone" dataKey="demand" stroke="#111827" fill="#fde047" name="Observed demand"/>
          </AreaChart>
        </ResponsiveContainer>
      </div>}
      {rows.length > 0 && <p className="mt-2 text-xs text-neutral-500">{rows.length.toLocaleString()} matching observations loaded.</p>}
    </Panel>
    <Panel title="Historical observations">
      {!resource.loading && !resource.error && <DataTable rows={rows.slice(-250).reverse()}
        columns={["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Demand_Observed", "Demand_Source"]}/>}
    </Panel>
  </div>;
}

function AnomalyMonitorPage() {
  const resource = useResource<DataRow[]>("/anomalies", { limit: 10000 });
  const [search, setSearch] = useState("");
  const rows = (resource.data ?? []).filter(row => {
    const searchable = [row.SKU_ID, row.Region, row.Anomaly_Type, row.Anomaly_Reason]
      .map(value => String(value ?? "")).join(" ").toLowerCase();
    return searchable.includes(search.toLowerCase());
  });
  const flagged = rows.filter(row => row.Anomaly_Type != null).length;
  return <div className="space-y-5">
    <div className="grid gap-4 sm:grid-cols-3">
      <MetricCard label="Rows loaded" value={resource.data?.length} sub="Existing anomaly register" tone="sky"/>
      <MetricCard label="Flagged rows" value={flagged} sub="Rows with an anomaly type" tone="yellow"/>
      <MetricCard label="Matching rows" value={rows.length} sub="After current search"/>
    </div>
    <Panel title="Anomaly register">
      <input aria-label="Search anomalies" className="mb-4 w-full max-w-md border-2 border-ink bg-white p-2 text-sm"
        value={search} onChange={event => setSearch(event.target.value)} placeholder="Search SKU, region, type, or reason"/>
      <ResourceNotice loading={resource.loading} error={resource.error} empty={!rows.length} retry={resource.refresh}/>
      {!resource.loading && !resource.error && <DataTable rows={rows.slice(-500).reverse()}
        columns={["Date", "SKU_ID", "Region", "Demand_Observed", "Anomaly_Type", "Anomaly_Reason", "negative_units_flag", "invalid_price_flag", "revenue_mismatch_flag"]}/>}
    </Panel>
  </div>;
}

const MACRO_INDICATORS: Record<string, { label: string; unit: string }> = {
  ISM_Manufacturing_PMI: { label: "Manufacturing PMI", unit: "points" },
  Auto_Production_YoY_Pct: { label: "Auto production growth", unit: "%" },
  Vehicle_Inventory_Days: { label: "Vehicle inventory", unit: "days" },
  Raw_Material_Cost_Index: { label: "Raw material cost index", unit: "index" },
  New_Vehicle_Orders_Index: { label: "New vehicle orders", unit: "index" },
  Industrial_Util_Rate_Pct: { label: "Industrial utilization", unit: "%" },
  Fuel_Price_Index: { label: "Fuel price index", unit: "index" },
  EV_Adoption_Index: { label: "EV adoption index", unit: "index" },
};

function macroMonth(value: unknown) {
  if (typeof value !== "string") return "";
  return value.match(/^\d{4}-\d{2}/)?.[0] ?? "";
}

function macroValue(key: string, value: unknown) {
  if (typeof value !== "number" || !Number.isFinite(value)) return null;
  return value;
}

function formatMacroValue(key: string, value: unknown) {
  const number = macroValue(key, value);
  if (number === null) return "—";
  const formatted = number.toLocaleString(undefined, { maximumFractionDigits: 1 });
  const unit = MACRO_INDICATORS[key]?.unit;
  return unit === "%" ? `${formatted}%` : unit ? `${formatted} ${unit}` : formatted;
}

function MacroIntelligencePage() {
  const resource = useResource<DataRow[]>("/macro");
  const rows = resource.data ?? [];
  const [indicator, setIndicator] = useState("Auto_Production_YoY_Pct");
  const indicatorKeys = useMemo(() => {
    const keys = rows.length ? Object.keys(rows[0]) : [];
    return keys.filter(key => !["Date", "Year", "Month"].includes(key)
      && rows.some(row => macroValue(key, row[key]) !== null));
  }, [rows]);
  const selectedIndicator = indicatorKeys.includes(indicator) ? indicator : indicatorKeys[0] ?? "";
  const columns = rows.length ? Object.keys(rows[0]) : [];
  const orderedRows = [...rows].sort((a, b) => macroMonth(a.Date).localeCompare(macroMonth(b.Date)));
  const latest = orderedRows[orderedRows.length - 1];
  const chartRows = orderedRows.map(row => ({
    Date: macroMonth(row.Date),
    value: macroValue(selectedIndicator, row[selectedIndicator]),
  })).filter(row => row.Date && row.value !== null);
  const label = MACRO_INDICATORS[selectedIndicator]?.label
    ?? selectedIndicator.replace(/_/g, " ");
  const quickMetrics = [
    ["Manufacturing PMI", "ISM_Manufacturing_PMI", "bg-sky"],
    ["Auto production growth", "Auto_Production_YoY_Pct", "bg-yellow"],
    ["Raw material cost", "Raw_Material_Cost_Index", "bg-lime"],
    ["EV adoption index", "EV_Adoption_Index", "bg-white"],
  ];

  return <div className="space-y-5">
    <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
      {quickMetrics.map(([title, key, tone]) => <MetricCard key={key} label={title}
        value={formatMacroValue(key, latest?.[key])}
        sub={latest ? `Latest available · ${macroMonth(latest.Date)}` : "No observation available"}
        tone={tone}/>)}
    </div>
    <Panel title="Macro indicator trends" action={<label className="text-xs font-black uppercase">
      Indicator
      <select aria-label="Macro indicator" className="ml-2 border-2 border-ink bg-white p-2 text-sm"
        value={selectedIndicator} onChange={event => setIndicator(event.target.value)}>
        {indicatorKeys.map(key => <option key={key} value={key}>
          {MACRO_INDICATORS[key]?.label ?? key.replace(/_/g, " ")}
        </option>)}
      </select>
    </label>}>
      <ResourceNotice loading={resource.loading} error={resource.error} empty={!chartRows.length} retry={resource.refresh}/>
      {chartRows.length > 0 && <div className="h-[340px] border-2 border-neutral-200 bg-white p-2"
        data-testid="macro-indicator-chart" data-values={JSON.stringify(chartRows)}>
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={chartRows} margin={{ top: 8, right: 12, bottom: 4, left: 4 }}>
            <CartesianGrid stroke="#e5e5e5" strokeDasharray="3 3"/>
            <XAxis dataKey="Date" minTickGap={24} tick={{ fontSize: 10 }}/>
            <YAxis tickFormatter={value => formatMacroValue(selectedIndicator, Number(value))}/>
            <Tooltip formatter={value => formatMacroValue(selectedIndicator, Number(value))}/>
            <Area type="monotone" dataKey="value" stroke="#111827" fill="#fde047"
              fillOpacity={0.55} name={label}/>
          </AreaChart>
        </ResponsiveContainer>
      </div>}
      <p className="mt-2 text-[10px] text-neutral-500">
        Monthly observations from the existing macro artifact; growth values are shown as percentages.
      </p>
    </Panel>
    <details className="card p-4 md:p-5">
      <summary className="cursor-pointer font-black">
        View source observations ({rows.length.toLocaleString()} months)
      </summary>
      {rows.length > 0 && <div className="mt-4">
        <DataTable rows={[...rows].reverse()} columns={columns}/>
      </div>}
    </details>
  </div>;
}

function ScenarioSimulatorPage() {
  const [multiplier, setMultiplier] = useState(1);
  const [result, setResult] = useState<DataRow | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  async function simulate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const response = await api.post<DataRow>("/scenarios/simulate", { demand_multiplier: multiplier });
      setResult(response.data);
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setLoading(false);
    }
  }
  return <div className="space-y-5">
    <Panel title="Forecast sensitivity" action={<ForecastExplanation pageKey="scenario-simulator"
      status={loading ? "Calculating the requested sensitivity scenario."
        : error ? `Scenario request failed: ${error}`
          : result ? "Scenario values returned by the API."
            : "No scenario has been calculated yet."}
      whatGoesIn={[
        "The total units in the currently saved forecast.",
        "The demand multiplier selected on this page (0× to 3×).",
      ]}
      howItWorks={[
        "The API sums the saved forecast, multiplies that baseline by the selected multiplier, and rounds the scenario total.",
        "This is a sensitivity calculation; it does not run the forecasting models again.",
      ]}
      howToRead={[
        "Compare baseline units with scenario units; the difference is scenario minus baseline.",
        "The result is a portfolio total, not a new monthly forecast curve.",
      ]}
      limitations={[
        typeof result?.note === "string" ? result.note : "The API provides no scenario result yet.",
        "The scenario endpoint does not return the forecast's model or date bounds.",
      ]}
      technicalDetails={[
        "The API accepts demand_multiplier from 0 to 3 and returns baseline_units, scenario_units, multiplier, and note.",
      ]}/>}>
      <p className="mb-4 max-w-3xl text-sm text-neutral-600">Apply a demand multiplier to the currently saved forecast. This is a sensitivity calculation, not a causal economic forecast.</p>
      <form className="grid gap-4 md:grid-cols-[1fr_auto]" onSubmit={simulate}>
        <label className="text-xs font-black uppercase">Demand multiplier: {multiplier.toFixed(2)}×
          <input aria-label="Demand multiplier" type="range" min="0" max="3" step="0.05"
            value={multiplier} onChange={event => setMultiplier(Number(event.target.value))}
            className="mt-3 block w-full accent-yellow-500"/>
          <span className="mt-1 flex justify-between text-[10px] font-semibold"><span>0×</span><span>1× baseline</span><span>3×</span></span>
        </label>
        <button className="btn h-fit bg-yellow px-4 py-2 text-sm font-black"
          disabled={loading} type="submit">{loading ? "CALCULATING…" : "SIMULATE SCENARIO"}</button>
      </form>
      {loading && <ResourceNotice loading/>}
      {error && <ResourceNotice error={error}/>}
      {result && <div className="mt-5 grid gap-4 sm:grid-cols-3">
        <MetricCard label="Baseline units" value={result.baseline_units} sub="Saved forecast total"/>
        <MetricCard label="Scenario units" value={result.scenario_units} sub={`${multiplier.toFixed(2)}× multiplier`} tone="lime"/>
        <MetricCard label="Change" value={Number(result.scenario_units) - Number(result.baseline_units)} sub="Scenario minus baseline" tone="sky"/>
        <p className="text-xs text-neutral-500 sm:col-span-3">{valueText(result.note)}</p>
      </div>}
      {!result && !loading && !error && <p className="mt-5 text-sm text-neutral-600">Submit a multiplier to run the saved-forecast sensitivity calculation.</p>}
    </Panel>
  </div>;
}

function ProcurementPage() {
  const resource = useResource<DataRow[]>("/procurement");
  const [search, setSearch] = useState("");
  const rows = (resource.data ?? []).filter(row =>
    String(row.SKU_ID ?? "").toLowerCase().includes(search.toLowerCase())
  );
  return <div className="space-y-5">
    <div className="grid gap-4 sm:grid-cols-2">
      <MetricCard label="Top SKU records" value={resource.data?.length} sub="Existing procurement API returns top 30"/>
      <MetricCard label="Forecast units in list" value={(resource.data ?? []).reduce((total, row) => total + Number(row.Units_Sold_Forecast ?? 0), 0)}
        sub="Sum of the displayed high-demand SKUs" tone="lime"/>
    </div>
    <Panel title="Highest forecast demand by SKU" action={<ForecastExplanation pageKey="procurement"
      status={resource.loading ? "Loading forecast totals."
        : resource.error ? `Procurement forecast request failed: ${resource.error}`
          : `${resource.data?.length ?? 0} SKU totals returned.`}
      whatGoesIn={[
        "Saved forecast quantities grouped by SKU across the rows returned by the procurement API.",
        "The SKU search only filters this returned list; it does not request a new forecast.",
      ]}
      howItWorks={[
        "The API sums forecast units by SKU, sorts the totals from highest to lowest, and returns at most 30 SKUs.",
      ]}
      howToRead={[
        "Each bar and table row is a saved forecast total for one SKU over the artifact's horizon.",
        "A high total is a demand ranking, not a recommended order quantity.",
      ]}
      limitations={[
        "This endpoint does not return forecast date bounds, model identity, inventory, or lead-time data.",
        "No calibrated forecast intervals are provided by this endpoint.",
      ]}
      technicalDetails={[
        "The procurement API groups final_submission.csv by SKU_ID and sums Units_Sold_Forecast.",
      ]}/>}>
      <input aria-label="Search procurement SKU" className="mb-4 w-full max-w-md border-2 border-ink bg-white p-2 text-sm"
        value={search} onChange={event => setSearch(event.target.value)} placeholder="Filter SKU"/>
      <ResourceNotice loading={resource.loading} error={resource.error} empty={!rows.length} retry={resource.refresh}/>
      {rows.length > 0 && <div className="h-[340px]">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="SKU_ID" angle={-30} textAnchor="end" height={70}/><YAxis/><Tooltip/>
            <Bar dataKey="Units_Sold_Forecast" fill="#eab308" name="Forecast units"/>
          </BarChart>
        </ResponsiveContainer>
      </div>}
      {!resource.loading && !resource.error && <DataTable rows={rows} columns={["SKU_ID", "Units_Sold_Forecast"]}/>}
    </Panel>
  </div>;
}

function LifecyclePage() {
  const resource = useResource<DataRow[]>("/lifecycle");
  const [search, setSearch] = useState("");
  const [status, setStatus] = useState("All statuses");
  const allRows = resource.data ?? [];
  const statuses = Array.from(new Set(allRows.map(row => String(row.Lifecycle_Status ?? "Unknown")))).sort();
  const rows = allRows.filter(row => {
    const matchesText = [row.SKU_ID, row.Product_Family, row.Replaces_SKU]
      .some(value => String(value ?? "").toLowerCase().includes(search.toLowerCase()));
    return matchesText && (status === "All statuses" || row.Lifecycle_Status === status);
  });
  return <Panel title="SKU lifecycle register">
    <div className="mb-4 flex flex-wrap gap-3">
      <input aria-label="Search lifecycle" className="min-w-[220px] border-2 border-ink bg-white p-2 text-sm"
        value={search} onChange={event => setSearch(event.target.value)} placeholder="Search SKU or family"/>
      <select aria-label="Lifecycle status" className="border-2 border-ink bg-white p-2 text-sm"
        value={status} onChange={event => setStatus(event.target.value)}>
        <option>All statuses</option>{statuses.map(value => <option key={value}>{value}</option>)}
      </select>
    </div>
    <ResourceNotice loading={resource.loading} error={resource.error} empty={!rows.length} retry={resource.refresh}/>
    {!resource.loading && !resource.error && <DataTable rows={rows.slice(0, 500)}
      columns={["SKU_ID", "Product_Family", "Lifecycle_Status", "Launch_Date", "EOL_Date", "Replaces_SKU"]}/>}
    {rows.length > 500 && <p className="mt-2 text-xs text-neutral-500">Showing 500 of {rows.length.toLocaleString()} matching records.</p>}
  </Panel>;
}

function validationFoldPeriod(rows: DataRow[]) {
  const origins = Array.from(new Set(rows.flatMap(row =>
    typeof row.fold_origin === "string" ? [row.fold_origin] : []
  ))).sort();
  return origins.length ? origins.join(", ") : null;
}

function ForecastConfidencePage() {
  const intervals = useResource<DataRow[]>("/forecast-confidence");
  const diagnostics = useResource<DataRow[]>("/v3/forecast-performance", { model: "SegmentAwareEnsemble" });
  const rows = intervals.data ?? [];
  const usable = diagnostics.data ?? [];
  const explanation = <ForecastExplanation pageKey="forecast-confidence"
    periodLabel="Validation fold origins"
    period={validationFoldPeriod(usable)}
    model="SegmentAwareEnsemble for the displayed fold-performance diagnostics; interval rows do not identify their model."
    status={intervals.loading ? "Checking for calibrated intervals."
      : intervals.error ? `Calibrated intervals unavailable: ${intervals.error}`
        : rows.length ? `${rows.length} interval rows returned.`
          : "No calibrated interval rows returned."}
    whatGoesIn={[
      rows.length ? "Interval records returned by the forecast-confidence API."
        : "Chronological V3 actual-versus-predicted fold metrics for SegmentAwareEnsemble.",
    ]}
    howItWorks={[
      rows.length ? "The page displays the interval records supplied by the API."
        : "Without interval records, it displays measured fold metrics instead; it does not derive per-forecast bounds from them.",
    ]}
    howToRead={[
      rows.length ? "Read the columns as returned; this endpoint provides no further interval-method description."
        : "WAPE, bias, MAE, and RMSE describe historical validation performance, not the uncertainty range of an individual forecast.",
    ]}
    limitations={[
      rows.length ? "The current interval response does not provide model or calibration-method metadata."
        : "Calibrated per-forecast intervals are not currently available.",
      "Historical fold variability is not an individual forecast confidence interval.",
    ]}
    technicalDetails={[
      "The fallback metrics are requested specifically for SegmentAwareEnsemble and include fold_origin, WAPE_pct, Bias_pct, MAE, and RMSE.",
    ]}/>;
  if (intervals.loading) return <Panel title="Forecast confidence" action={explanation}><ResourceNotice loading/></Panel>;
  if (!intervals.error && rows.length) return <Panel title="Calibrated forecast intervals" action={explanation}>
    <DataTable rows={rows.slice(0, 1000)} columns={Object.keys(rows[0]).slice(0, 8)}/>
  </Panel>;
  return <div className="space-y-5">
    <Panel title="Forecast confidence intervals" action={explanation}>
      <div className="border-2 border-ink bg-yellow p-4 text-sm" role="status">
        <p className="font-black">Calibrated intervals are not available.</p>
        <p className="mt-1">{intervals.error}</p>
        <p className="mt-2 text-xs">The V3 backtest below shows measured fold variability only; it is not presented as an individual forecast confidence interval.</p>
      </div>
      {intervals.refresh && <button className="btn mt-3 bg-white px-3 py-2 text-xs font-black" onClick={intervals.refresh}>CHECK AGAIN</button>}
    </Panel>
    <Panel title="Observed V3 fold performance">
      <ResourceNotice loading={diagnostics.loading} error={diagnostics.error} empty={!usable.length} retry={diagnostics.refresh}/>
      {usable.length > 0 && <DataTable rows={usable} columns={["fold_origin", "model", "WAPE_pct", "Bias_pct", "MAE", "RMSE"]}/>}
    </Panel>
  </div>;
}

function PlannerAssistantPage({ onNavigate }: { onNavigate: (page: string) => void }) {
  const [loaded, setLoaded] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [context, setContext] = useState<{
    overview: DataRow;
    procurement: DataRow[];
    champion: DataRow;
  } | null>(null);
  const [multiplier, setMultiplier] = useState(1);
  const [scenario, setScenario] = useState<DataRow | null>(null);
  const [scenarioLoading, setScenarioLoading] = useState(false);

  async function loadContext() {
    setLoading(true);
    setError("");
    try {
      const [overview, procurement, champion] = await Promise.all([
        api.get<DataRow>("/overview"),
        api.get<DataRow[]>("/procurement"),
        api.get<DataRow>("/v3/best-model"),
      ]);
      setContext({
        overview: overview.data,
        procurement: procurement.data,
        champion: champion.data,
      });
      setLoaded(true);
    } catch (reason) {
      setError(errorText(reason));
      setLoaded(false);
    } finally {
      setLoading(false);
    }
  }

  async function runScenario() {
    setScenarioLoading(true);
    setError("");
    try {
      const response = await api.post<DataRow>("/scenarios/simulate", { demand_multiplier: multiplier });
      setScenario(response.data);
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setScenarioLoading(false);
    }
  }

  useEffect(() => {
    void loadContext();
  }, []);

  return <div className="space-y-5">
    <Panel title="Planning snapshot · connected data" action={<ForecastExplanation pageKey="planner-assistant"
      period={null}
      model={context?.champion.champion
        ? `${String(context.champion.champion)} is the reported V3 champion; the saved forecast endpoint does not identify its producing model.`
        : null}
      status={loading ? "Loading planning data."
        : error ? `Planning data request failed: ${error}`
          : context ? "Saved forecast and planning data loaded."
            : "Planning data is not available."}
      whatGoesIn={[
        "The saved forecast total and top-SKU totals from the existing overview and procurement APIs.",
        "The V3 champion name from the best-model report and, when requested, a user-selected scenario multiplier.",
      ]}
      howItWorks={[
        "The snapshot reports existing API values; it does not generate a new forecast.",
        "The optional scenario reuses the saved forecast total and applies the selected multiplier.",
      ]}
      howToRead={[
        "Saved forecast units are portfolio totals; the SKU table is a ranking.",
        "The V3 champion is selected by outer-fold WAPE, but the page's saved forecast response does not say which model produced it.",
      ]}
      limitations={[
        "These APIs do not provide forecast date bounds, per-SKU model metadata, or individual confidence intervals.",
        "A scenario multiplier is sensitivity analysis, not a causal or inventory recommendation.",
      ]}
      technicalDetails={[
        "The page reads /overview, /procurement, /v3/best-model, and /scenarios/simulate; each keeps its own returned values.",
      ]}/>}>
      {loading && <ResourceNotice loading/>}
      {error && <ResourceNotice error={error} retry={loadContext}/>}
      {context && <>
        <div className="grid gap-4 sm:grid-cols-3">
          <MetricCard label="Historical demand" value={context.overview.historical_demand} sub="Observed records"/>
          <MetricCard label="Saved forecast units" value={context.overview.forecast_demand} sub="Current forecast artifact" tone="lime"/>
          <MetricCard label="V3 champion" value={context.champion.champion} sub="Selected by outer-fold WAPE" tone="sky"/>
        </div>
        <div className="mt-5">
          <h3 className="font-black">Priority review: highest forecast-volume SKUs</h3>
          <p className="mt-1 text-xs text-neutral-600">Sorted by the project’s existing procurement endpoint; this is a ranking, not an inventory recommendation.</p>
          <DataTable rows={context.procurement.slice(0, 10)} columns={["SKU_ID", "Units_Sold_Forecast"]}/>
        </div>
      </>}
    </Panel>
    <Panel title="What-if demand scenario">
      <label className="text-xs font-black uppercase">Multiplier: {multiplier.toFixed(2)}×
        <input aria-label="Planner demand multiplier" className="mt-3 block w-full accent-yellow-500"
          type="range" min="0" max="3" step="0.05" value={multiplier}
          onChange={event => { setMultiplier(Number(event.target.value)); setScenario(null); }}/>
      </label>
      <button className="btn mt-4 bg-yellow px-4 py-2 text-sm font-black"
        onClick={runScenario} disabled={scenarioLoading || !loaded}>
        {scenarioLoading ? "CALCULATING…" : "CALCULATE SCENARIO"}
      </button>
      {scenario && <div className="mt-4 grid gap-3 sm:grid-cols-3">
        <MetricCard label="Baseline" value={scenario.baseline_units} sub="Saved forecast units"/>
        <MetricCard label="Scenario" value={scenario.scenario_units} sub={`${multiplier.toFixed(2)}× case`} tone="lime"/>
        <MetricCard label="Difference" value={Number(scenario.scenario_units) - Number(scenario.baseline_units)} sub="Scenario minus baseline" tone="sky"/>
      </div>}
      <p className="mt-3 text-xs text-neutral-500">Planning figures come from existing forecast, procurement, and scenario API responses. No generated text or mock metrics are used.</p>
    </Panel>
    <div className="flex flex-wrap gap-2">
      <button className="btn bg-sky px-3 py-2 text-xs font-black" onClick={() => onNavigate("Procurement")}>OPEN PROCUREMENT</button>
      <button className="btn bg-lime px-3 py-2 text-xs font-black" onClick={() => onNavigate("Forecast & Accuracy")}>OPEN FORECAST ANALYTICS</button>
    </div>
  </div>;
}

export function WorkspacePage({ page, onNavigate }: {
  page: PageName;
  onNavigate: (page: string) => void;
}) {
  switch (page) {
    case "Data Health": return <DataHealthPage/>;
    case "Demand Explorer": return <DemandExplorerPage/>;
    case "Anomaly Monitor": return <AnomalyMonitorPage/>;
    case "Macro Intelligence": return <MacroIntelligencePage/>;
    case "Scenario Simulator": return <ScenarioSimulatorPage/>;
    case "Procurement": return <ProcurementPage/>;
    case "Lifecycle": return <LifecyclePage/>;
    case "Forecast Confidence": return <ForecastConfidencePage/>;
    case "Planner Assistant": return <PlannerAssistantPage onNavigate={onNavigate}/>;
  }
}
