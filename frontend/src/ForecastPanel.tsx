import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import {
  Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import ForecastExplanation from "./ForecastExplanation";
import {
  fetchForecastOptions,
  ForecastModel,
  ForecastOptions,
  ForecastRequest,
  ForecastResult,
  forecastErrorMessage,
  generateForecast,
} from "./forecastApi";

export default function ForecastPanel() {
  const [options, setOptions] = useState<ForecastOptions | null>(null);
  const [seriesMonths, setSeriesMonths] = useState<string[]>([]);
  const [sku, setSku] = useState("");
  const [region, setRegion] = useState("");
  const [startMonth, setStartMonth] = useState("");
  const [horizon, setHorizon] = useState(19);
  const [model, setModel] = useState<ForecastModel>("SegmentAwareEnsemble");
  const [result, setResult] = useState<ForecastResult | null>(null);
  const [loadingOptions, setLoadingOptions] = useState(true);
  const [loadingSeries, setLoadingSeries] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState("");
  const requestInFlight = useRef(false);

  useEffect(() => {
    let active = true;
    async function loadOptions() {
      try {
        const value = await fetchForecastOptions();
        if (!active) return;
        setOptions(value);
        const firstPair = value.sku_regions[0];
        if (!firstPair) throw new Error("No SKU-region forecasts are available.");
        setSku(firstPair.sku);
        setRegion(firstPair.region);
        const pairOptions = await fetchForecastOptions(firstPair.sku, firstPair.region);
        if (!active) return;
        setSeriesMonths(pairOptions.months);
        setStartMonth(pairOptions.months[0] ?? "");
        setHorizon(pairOptions.max_horizon_months);
      } catch (reason) {
        if (active) setError(forecastErrorMessage(reason));
      } finally {
        if (active) setLoadingOptions(false);
      }
    }
    void loadOptions();
    return () => {
      active = false;
    };
  }, []);

  async function loadSeriesMonths(selectedSku: string, selectedRegion: string) {
    setLoadingSeries(true);
    setSeriesMonths([]);
    setStartMonth("");
    setResult(null);
    setError("");
    try {
      const value = await fetchForecastOptions(selectedSku, selectedRegion);
      setSeriesMonths(value.months);
      setStartMonth(value.months[0] ?? "");
      setHorizon(value.max_horizon_months);
    } catch (reason) {
      setError(forecastErrorMessage(reason));
    } finally {
      setLoadingSeries(false);
    }
  }

  const availableHorizon = useMemo(() => {
    if (!options || !startMonth) return 0;
    const startIndex = seriesMonths.indexOf(startMonth);
    if (startIndex < 0) return 0;
    const [year, month] = startMonth.split("-").map(Number);
    let consecutiveMonths = 0;
    for (let index = startIndex; index < seriesMonths.length; index += 1) {
      const current = seriesMonths[index].split("-").map(Number);
      const monthOffset = (current[0] - year) * 12 + current[1] - month;
      if (monthOffset !== consecutiveMonths) break;
      consecutiveMonths += 1;
    }
    return Math.min(options.max_horizon_months, consecutiveMonths);
  }, [options, seriesMonths, startMonth]);
  const availableRegions = useMemo(() => {
    if (!options) return [];
    return options.sku_regions
      .filter(pair => pair.sku === sku)
      .map(pair => pair.region);
  }, [options, sku]);

  useEffect(() => {
    if (availableHorizon > 0 && horizon > availableHorizon) {
      setHorizon(availableHorizon);
    }
  }, [availableHorizon, horizon]);

  async function submitForecast(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (requestInFlight.current || !options || !sku || !region || !startMonth) return;
    requestInFlight.current = true;
    setGenerating(true);
    setError("");
    setResult(null);
    const request: ForecastRequest = {
      sku,
      region,
      start_month: startMonth,
      horizon_months: horizon,
      selected_model: model,
    };
    try {
      setResult(await generateForecast(request));
    } catch (reason) {
      setError(forecastErrorMessage(reason));
    } finally {
      requestInFlight.current = false;
      setGenerating(false);
    }
  }

  const months = result?.forecasts.map(row => row.month) ?? [];
  const chartValues = result?.forecasts.map(row => ({
    month: row.month,
    forecast_quantity: row.forecast_quantity,
  })) ?? [];
  const baseModels = options?.models.filter(value =>
    value === "CatBoost" || value === "LightGBM" || value === "XGBoost" || value === "LSTM"
  ) ?? [];
  const selectedModel = result?.selected_model ?? (options ? model : null);
  const modelDescription = selectedModel === "SegmentAwareEnsemble"
    ? `Combines ${baseModels.join(", ") || "the base models listed by the API"} with saved global and segment-specific weights.`
    : selectedModel === "WeightedAverage"
      ? `Combines ${baseModels.join(", ") || "the base models listed by the API"} with saved global weights.`
      : selectedModel === "SimpleAverage"
        ? `Averages predictions from ${baseModels.join(", ") || "the base models listed by the API"}.`
        : selectedModel
          ? `Uses the selected ${selectedModel} model without an ensemble.`
          : null;
  const explanation = <ForecastExplanation pageKey="forecast-accuracy"
    period={result
      ? `${result.forecast_period.start_month}–${result.forecast_period.end_month}`
      : startMonth ? `${startMonth} · ${horizon}-month request (not generated yet)` : null}
    model={result
      ? `${result.selected_model} (returned by the forecast API)`
      : selectedModel ? `${selectedModel} (selected; no successful forecast yet)` : null}
    status={loadingOptions ? "Loading supported models and forecast dates."
      : !options ? `Forecast options unavailable: ${error || "no response from the API"}`
        : generating ? "The forecast request is running."
          : loadingSeries ? "Loading dates for the selected SKU-region."
            : error ? `The latest forecast request failed: ${error}`
              : result ? "Forecast records returned by the API."
                : "No forecast has been generated for the current selection."}
    whatGoesIn={[
      "Cleaned monthly Demand_Observed history for the selected SKU and region; test keys provide the allowed future months.",
      "Tree models use SKU/region, available product categories, calendar seasonality, demand lags (1, 2, 3, 6, 12, 18, 24 months), and rolling means/standard deviations (3, 6, 12 months).",
      "The LSTM uses a 12-month demand sequence, observation flags, month seasonality, and learned SKU-series and region embeddings.",
    ]}
    howItWorks={[
      modelDescription ?? "The selected forecasting method is not confirmed until the model-options API responds.",
      "Each future month is predicted in order; its prediction is added to history before calculating later-month lags.",
      "The API applies available launch/end-of-life gates and clips quantities below zero.",
    ]}
    howToRead={[
      "The chart and table show the same API-returned monthly quantities in units.",
      "The total and monthly average summarize the requested SKU, region, and period.",
      "The validation charts elsewhere on this page compare historical actuals with backtest predictions; they are not this request's confidence range.",
    ]}
    limitations={[
      "This endpoint returns point forecasts, not calibrated per-month confidence intervals.",
      "Recursive lag updates mean errors can carry into later forecast months.",
      "The request is limited to months available in the test-key artifact and a maximum 19-month horizon.",
    ]}
    technicalDetails={[
      "Tree feature columns include SKU_ID, Region, Product_Family, Business_Unit, Powertrain_Application, Size_Class, Sales_Channel, Year, Month, Quarter, Month_sin, Month_cos, the listed lags, and roll_mean/roll_std windows.",
      "The saved SegmentAwareEnsemble configuration contains global and per-segment weights; weights are calibrated using fold-local inner chronological validation.",
      "The aggregate trend on this page comes from the saved final-submission artifact; its API response does not include a model identifier.",
    ]}/>;

  return <section className={`card p-4 md:p-5 ${!loadingOptions && !options ? "border-red-700 bg-yellow" : ""}`}>
    <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
      {loadingOptions
        ? <p role="status">Loading forecast options…</p>
        : !options
          ? <p role="alert">Could not load forecast options: {error || "No forecast data is available."}</p>
          : <div>
        <h2 className="text-lg font-black">Generate SKU-region forecast</h2>
        <p className="text-xs text-neutral-500">
          Requests use the trained V3 artifacts and saved ensemble configuration.
        </p>
      </div>}
      {explanation}
    </div>
    {options && !loadingOptions && <>
    <form className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5" onSubmit={submitForecast}>
      <label className="text-xs font-black uppercase">SKU
        <select aria-label="SKU" className="mt-1 w-full border-2 border-ink bg-white p-2 text-sm"
          value={sku} disabled={generating || loadingSeries}
          onChange={event => {
            const selectedSku = event.target.value;
            const pair = options.sku_regions.find(item => item.sku === selectedSku
              && item.region === region)
              ?? options.sku_regions.find(item => item.sku === selectedSku);
            setSku(selectedSku);
            if (pair) {
              setRegion(pair.region);
              void loadSeriesMonths(selectedSku, pair.region);
            }
          }}>
          {options.sku_ids.map(value => <option key={value} value={value}>{value}</option>)}
        </select>
      </label>
      <label className="text-xs font-black uppercase">Region
        <select aria-label="Region" className="mt-1 w-full border-2 border-ink bg-white p-2 text-sm"
          value={region} disabled={generating || loadingSeries}
          onChange={event => {
            const selectedRegion = event.target.value;
            setRegion(selectedRegion);
            void loadSeriesMonths(sku, selectedRegion);
          }}>
          {availableRegions.map(value => <option key={value} value={value}>{value}</option>)}
        </select>
      </label>
      <label className="text-xs font-black uppercase">Start month
        <select aria-label="Start month" className="mt-1 w-full border-2 border-ink bg-white p-2 text-sm"
          value={startMonth} disabled={generating || loadingSeries}
          onChange={event => { setStartMonth(event.target.value); setResult(null); setError(""); }}>
          {seriesMonths.map(value => <option key={value} value={value}>{value}</option>)}
        </select>
      </label>
      <label className="text-xs font-black uppercase">Horizon
        <select aria-label="Forecast horizon" className="mt-1 w-full border-2 border-ink bg-white p-2 text-sm"
          value={horizon} disabled={generating || loadingSeries}
          onChange={event => { setHorizon(Number(event.target.value)); setResult(null); setError(""); }}>
          {Array.from({ length: availableHorizon }, (_, index) => index + 1)
            .map(value => <option key={value} value={value}>{value} {value === 1 ? "month" : "months"}</option>)}
        </select>
      </label>
      <label className="text-xs font-black uppercase">Model
        <select aria-label="Forecast model" className="mt-1 w-full border-2 border-ink bg-white p-2 text-sm"
          value={model} disabled={generating || loadingSeries}
          onChange={event => { setModel(event.target.value as ForecastModel); setResult(null); setError(""); }}>
          {options.models.map(value => <option key={value} value={value}>{value}</option>)}
        </select>
      </label>
      <div className="sm:col-span-2 xl:col-span-5">
        <button className="btn bg-yellow px-4 py-2 text-sm font-black"
          type="submit" disabled={generating || loadingSeries || !availableHorizon}>
          {generating ? "GENERATING FORECAST…" : "GENERATE FORECAST"}
        </button>
      </div>
    </form>

    {generating && <p className="mt-4 text-sm font-bold" role="status">Generating forecast from trained V3 models…</p>}
    {loadingSeries && <p className="mt-4 text-sm font-bold" role="status">Loading dates for this SKU-region…</p>}
    {error && !loadingOptions && <p className="mt-4 border-2 border-ink bg-yellow p-3 text-sm font-bold" role="alert">{error}</p>}
    {!generating && !error && !result && <p className="mt-4 text-sm text-neutral-600">
      Choose a SKU, region, start month, horizon and model, then generate a forecast.
    </p>}

    {result && <>
      <div className="mt-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <div className="border-2 border-ink bg-lime p-3">
          <div className="text-[10px] font-black uppercase">Selected model</div>
          <div className="mt-1 font-black" data-testid="selected-model">{result.selected_model}</div>
        </div>
        <div className="border-2 border-ink bg-white p-3">
          <div className="text-[10px] font-black uppercase">Forecast period</div>
          <div className="mt-1 font-black">{result.forecast_period.start_month} – {result.forecast_period.end_month}</div>
        </div>
        <div className="border-2 border-ink bg-white p-3">
          <div className="text-[10px] font-black uppercase">Total forecast</div>
          <div className="mt-1 font-black">{result.summary.total_forecast_quantity.toLocaleString(undefined, { maximumFractionDigits: 2 })}</div>
        </div>
        <div className="border-2 border-ink bg-white p-3">
          <div className="text-[10px] font-black uppercase">Average per month</div>
          <div className="mt-1 font-black">{result.summary.average_monthly_quantity.toLocaleString(undefined, { maximumFractionDigits: 2 })}</div>
        </div>
      </div>
      <div className="mt-5">
        <h3 className="font-black">Monthly forecast · {result.sku} / {result.region}</h3>
        <div className="mt-2 h-[280px]" data-testid="forecast-chart"
          data-values={JSON.stringify(chartValues)}>
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={chartValues}>
              <CartesianGrid strokeDasharray="3 3"/>
              <XAxis dataKey="month"/>
              <YAxis/>
              <Tooltip/>
              <Area type="monotone" dataKey="forecast_quantity" stroke="#111827"
                fill="#fde047" name={result.selected_model}/>
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>
      <div className="mt-4 overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead><tr className="border-b-2 border-ink text-xs uppercase">
            <th className="p-2">Month</th><th className="p-2">SKU</th>
            <th className="p-2">Region</th><th className="p-2">Forecast quantity</th>
            <th className="p-2">Model</th>
          </tr></thead>
          <tbody>{result.forecasts.map(row => <tr key={row.month}
            className="border-b border-neutral-200" data-testid="forecast-row"
            data-forecast-quantity={row.forecast_quantity}>
            <td className="p-2">{row.month}</td><td className="p-2">{row.sku}</td>
            <td className="p-2">{row.region}</td>
            <td className="p-2">{row.forecast_quantity.toLocaleString(undefined, { maximumFractionDigits: 2 })}</td>
            <td className="p-2">{row.selected_model}</td>
          </tr>)}</tbody>
        </table>
      </div>
      {months.length === 0 && <p className="mt-3 text-sm">No forecast rows were returned for this selection.</p>}
    </>}
    </>}
  </section>;
}
