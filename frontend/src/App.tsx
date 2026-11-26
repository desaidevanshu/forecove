import { useEffect, useState } from "react";
import {
  Activity, AlertTriangle, Boxes, BrainCircuit,
  Database, Gauge, GitBranch, PackageCheck, RefreshCw, Search,
  ShieldCheck, SlidersHorizontal, TrendingUp, Menu, X
} from "lucide-react";
import {
  Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis,
  BarChart, Bar, LineChart, Line, Legend
} from "recharts";
import api from "./api";
import ForecastPanel from "./ForecastPanel";
import { OverviewPage, WorkspacePage } from "./WorkspacePages";

type Overview = {
  historical_rows: number; historical_demand: number; sku_count: number;
  region_count: number; product_family_count: number;
  forecast_rows: number; forecast_demand: number;
  forecast_available: boolean;
};

const nav = [
  ["Overview", Gauge], ["Data Health", Database], ["Demand Explorer", Search],
  ["Anomaly Monitor", AlertTriangle], ["Forecast & Accuracy", TrendingUp],
  ["Macro Intelligence", Activity], ["Scenario Simulator", SlidersHorizontal],
  ["Procurement", PackageCheck], ["Lifecycle", GitBranch],
  ["Forecast Confidence", ShieldCheck], ["Planner Assistant", BrainCircuit],
] as const;

type ModelComparison = {
  model: string;
  WAPE_pct_mean?: number;
  Bias_pct_mean?: number;
  MAE_mean?: number;
  RMSE_mean?: number;
  train_WAPE_pct_mean?: number;
  generalization_gap_WAPE_pct_mean?: number;
};

type MonthlyBacktest = {
  fold_origin: string;
  model: string;
  Date: string;
  actual: number;
  prediction: number;
};

function V3Analytics() {
  const [models,setModels] = useState<ModelComparison[]>([]);
  const [regional,setRegional] = useState<Record<string, any>[]>([]);
  const [families,setFamilies] = useState<Record<string, any>[]>([]);
  const [monthly,setMonthly] = useState<MonthlyBacktest[]>([]);
  const [forecastTrend,setForecastTrend] = useState<Record<string, any>[]>([]);
  const [weights,setWeights] = useState<{models:string[];global:number[];segments:Record<string,number[]>}|null>(null);
  const [diagnostics,setDiagnostics] = useState<{residual_analysis:Record<string,any>[];feature_importance:Record<string,any>[];learning_curves:Record<string,any>[]} | null>(null);
  const [training,setTraining] = useState<Record<string,any> | null>(null);
  const [startError,setStartError] = useState("");
  const [starting,setStarting] = useState(false);
  const [model,setModel] = useState("CatBoost");
  const [fold,setFold] = useState("");
  const [loading,setLoading] = useState(true);
  const [error,setError] = useState("");

  useEffect(()=>{
    let active=true;
    async function load() {
      try {
        const [modelResponse,regionResponse,familyResponse,monthlyResponse,
          trendResponse,weightResponse,diagnosticResponse,statusResponse] = await Promise.all([
          api.get("/v3/model-comparison"),
          api.get("/v3/regional-metrics"),
          api.get("/v3/product-family-metrics"),
          api.get("/v3/monthly-backtest"),
          api.get("/v3/forecast-trend").catch(()=>({data:[]})),
          api.get("/v3/ensemble-configuration"),
          api.get("/v3/diagnostics"),
          api.get("/v3/training-status"),
        ]);
        if (!active) return;
        setModels(modelResponse.data);
        setRegional(regionResponse.data);
        setFamilies(familyResponse.data);
        setMonthly(monthlyResponse.data);
        setForecastTrend(trendResponse.data);
        setWeights(weightResponse.data);
        setDiagnostics(diagnosticResponse.data);
        setTraining(statusResponse.data);
        const available = modelResponse.data.map((item:ModelComparison)=>item.model);
        if (available.length && !available.includes(model)) setModel(available[0]);
        const folds: string[] = Array.from(
          new Set<string>(monthlyResponse.data.map((item:MonthlyBacktest)=>item.fold_origin))
        ).sort();
        if (folds.length) setFold(folds[folds.length-1]);
      } catch {
        if (active) setError("V3 reports are not available yet. Run the V3 backtest, training and forecast stages.");
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return ()=>{active=false;};
  },[]);
  useEffect(()=>{
    const timer=window.setInterval(async()=>{
      try {
        const response=await api.get("/v3/training-status");
        setTraining(response.data);
      } catch {
        return;
      }
    },5000);
    return ()=>window.clearInterval(timer);
  },[]);

  const foldRows = monthly.filter(row=>row.model===model && row.fold_origin===fold);
  const regionRows = regional.filter(row=>row.model===model && row.fold_origin===fold);
  const familyRows = families.filter(row=>row.model===model && row.fold_origin===fold);
  const champion = models.filter(row=>row.WAPE_pct_mean!==undefined)
    .sort((a,b)=>(a.WAPE_pct_mean??Infinity)-(b.WAPE_pct_mean??Infinity))[0];

  if (loading) return <div className="card p-6 font-bold">Loading validated V3 artifacts…</div>;
  if (error) return <div className="card border-red-700 bg-yellow p-5 text-sm font-bold">{error}</div>;

  return <div className="space-y-5">
    {training?.status && <div className="card flex flex-wrap items-center justify-between gap-3 p-4">
      <div><div className="text-xs font-black uppercase tracking-widest">Training job</div>
        <div className="mt-1 text-sm font-bold">{training.status}{training.stage?` · ${training.stage}`:""}</div></div>
      {champion && <div className="border-2 border-ink bg-lime px-3 py-2 text-xs font-black">OUT-OF-SAMPLE CHAMPION: {champion.model}</div>}
    </div>}
    <div className="flex flex-wrap items-center gap-3">
      <button className="btn bg-yellow px-4 py-2 text-sm font-black" disabled={starting || training?.status==="queued" || training?.status==="running"} onClick={async()=>{
        setStarting(true); setStartError("");
        try {
          const response=await api.post("/v3/train",{stage:"all"});
          setTraining(response.data);
        } catch {
          setStartError("Could not start V3. Check that the API is healthy and no training job is already active.");
        } finally {
          setStarting(false);
        }
      }}>{starting?"STARTING…":"RUN FULL V3 WORKFLOW"}</button>
      {startError && <span className="text-xs font-bold">{startError}</span>}
    </div>
    <div className="flex flex-wrap gap-3">
      <label className="text-xs font-black uppercase">Model
        <select className="ml-2 border-2 border-ink bg-white p-2" value={model} onChange={event=>setModel(event.target.value)}>
          {models.map(item=><option key={item.model}>{item.model}</option>)}
        </select>
      </label>
      <label className="text-xs font-black uppercase">Validation fold
        <select className="ml-2 border-2 border-ink bg-white p-2" value={fold} onChange={event=>setFold(event.target.value)}>
          {[...new Set(monthly.map(item=>item.fold_origin))].sort().map(value=><option key={value}>{value}</option>)}
        </select>
      </label>
    </div>
    <section className="card p-4 md:p-5">
      <h2 className="text-lg font-black">Out-of-sample model comparison</h2>
      <div className="mt-3 overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead><tr className="border-b-2 border-ink text-xs uppercase"><th className="p-2">Model</th><th className="p-2">WAPE</th><th className="p-2">Bias</th><th className="p-2">Train WAPE</th><th className="p-2">Gap</th><th className="p-2">MAE</th><th className="p-2">RMSE</th></tr></thead>
          <tbody>{models.map(item=><tr key={item.model} className="border-b border-neutral-200">
            <td className="p-2 font-bold">{item.model}</td>
            <td className="p-2">{item.WAPE_pct_mean?.toFixed(2) ?? "—"}%</td>
            <td className="p-2">{item.Bias_pct_mean?.toFixed(2) ?? "—"}%</td>
            <td className="p-2">{item.train_WAPE_pct_mean?.toFixed(2) ?? "—"}%</td>
            <td className="p-2">{item.generalization_gap_WAPE_pct_mean?.toFixed(2) ?? "—"}%</td>
            <td className="p-2">{item.MAE_mean?.toFixed(2) ?? "—"}</td>
            <td className="p-2">{item.RMSE_mean?.toFixed(2) ?? "—"}</td>
          </tr>)}</tbody>
        </table>
      </div>
    </section>
    <ForecastPanel/>
    <section className="card p-4 md:p-5">
      <h2 className="text-lg font-black">Actual versus predicted · {fold}</h2>
      <div className="mt-3 h-[300px]">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={foldRows}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="Date"/><YAxis/><Tooltip/><Legend/>
            <Line type="monotone" dataKey="actual" stroke="#111827" strokeWidth={2} dot={false} name="Actual"/>
            <Line type="monotone" dataKey="prediction" stroke="#65a30d" strokeWidth={2} dot={false} name="Predicted"/>
          </LineChart>
        </ResponsiveContainer>
      </div>
    </section>
    <div className="grid gap-5 xl:grid-cols-2">
      <section className="card p-4 md:p-5">
        <h2 className="text-lg font-black">Regional WAPE · {model}</h2>
        <div className="mt-3 h-[280px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={regionRows}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="segment" angle={-20} textAnchor="end" height={65}/><YAxis/><Tooltip/>
              <Bar dataKey="WAPE_pct" fill="#eab308" name="WAPE %"/>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="mt-2 grid grid-cols-2 gap-2 text-xs">
          {regionRows.map(row=><div key={row.segment} className="border-b border-neutral-200 py-1 font-semibold">
            {row.segment}: WAPE {Number(row.WAPE_pct).toFixed(2)}% · Bias {Number(row.Bias_pct).toFixed(2)}%
          </div>)}
        </div>
      </section>
      <section className="card p-4 md:p-5">
        <h2 className="text-lg font-black">Product-family WAPE · {model}</h2>
        <div className="mt-3 h-[280px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={familyRows}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="segment" angle={-20} textAnchor="end" height={65}/><YAxis/><Tooltip/>
              <Bar dataKey="WAPE_pct" fill="#84cc16" name="WAPE %"/>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
    <section className="card p-4 md:p-5">
      <h2 className="text-lg font-black">Final 19-month forecast</h2>
      <div className="mt-3 h-[300px]">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={forecastTrend}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="Date"/><YAxis/><Tooltip/>
            <Area type="monotone" dataKey="Units_Sold_Forecast" stroke="#111827" fill="#fde047" name="Forecast units"/>
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </section>
    <div className="grid gap-5 xl:grid-cols-2">
      <section className="card p-4 md:p-5">
        <h2 className="text-lg font-black">Weighted ensemble contributions</h2>
        {weights && <div className="mt-3 grid gap-2 sm:grid-cols-2">
          {weights.models.map((name,index)=><div key={name} className="border-2 border-ink bg-white p-3 text-sm font-bold">
            {name}<span className="float-right">{(weights.global[index]*100).toFixed(1)}%</span>
          </div>)}
        </div>}
        <p className="mt-3 text-xs text-neutral-600">Weights are calibrated on fold-local inner chronological validation only.</p>
      </section>
      <section className="card p-4 md:p-5">
        <h2 className="text-lg font-black">Residual diagnostics</h2>
        <div className="mt-3 max-h-[230px] overflow-auto">
          <table className="w-full text-left text-xs"><thead><tr className="border-b-2 border-ink"><th className="p-2">Fold / model</th><th className="p-2">Mean residual</th><th className="p-2">P05</th><th className="p-2">P95</th></tr></thead>
            <tbody>{diagnostics?.residual_analysis.filter(row=>row.model===model).map((row,index)=><tr key={`${row.fold_origin}-${index}`} className="border-b border-neutral-200">
              <td className="p-2">{row.fold_origin}</td><td className="p-2">{Number(row.residual_mean).toFixed(2)}</td><td className="p-2">{Number(row.residual_p05).toFixed(2)}</td><td className="p-2">{Number(row.residual_p95).toFixed(2)}</td>
            </tr>)}</tbody>
          </table>
        </div>
      </section>
    </div>
    <section className="card p-4 md:p-5">
      <h2 className="text-lg font-black">Feature importance · {model}</h2>
      <div className="mt-3 max-h-[220px] overflow-auto">
        <table className="w-full text-left text-xs"><thead><tr className="border-b-2 border-ink"><th className="p-2">Feature</th><th className="p-2">Importance</th><th className="p-2">Fold</th></tr></thead>
          <tbody>{diagnostics?.feature_importance.filter(row=>row.model===model).slice(0,40).map((row,index)=><tr key={`${row.feature}-${row.fold_origin}-${index}`} className="border-b border-neutral-200"><td className="p-2">{row.feature}</td><td className="p-2">{Number(row.importance).toFixed(3)}</td><td className="p-2">{row.fold_origin}</td></tr>)}</tbody>
        </table>
      </div>
    </section>
    <section className="card p-4 md:p-5">
      <h2 className="text-lg font-black">LSTM learning curves</h2>
      <div className="mt-3 h-[260px]">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={diagnostics?.learning_curves.filter(row=>row.model==="LSTM" && row.phase==="inner_validation")}>
            <CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="epoch"/><YAxis/><Tooltip/><Legend/>
            <Line type="monotone" dataKey="train_loss" stroke="#111827" strokeWidth={2} name="Training loss"/>
            <Line type="monotone" dataKey="validation_loss" stroke="#eab308" strokeWidth={2} name="Validation loss"/>
          </LineChart>
        </ResponsiveContainer>
      </div>
    </section>
  </div>;
}

export default function App() {
  const [page,setPage] = useState("Overview");
  const [overview,setOverview] = useState<Overview|null>(null);
  const [error,setError] = useState("");
  const [loading,setLoading] = useState(true);
  const [mobileOpen,setMobileOpen] = useState(false);

  async function loadOverview() {
    setLoading(true); setError("");
    try { const {data}=await api.get("/overview"); setOverview(data); }
    catch { setError("Analytics are not available yet. Place the supplied CSV files in data/raw and run the ML pipeline."); }
    finally { setLoading(false); }
  }
  useEffect(()=>{ loadOverview(); },[]);

  const isReady = Boolean(overview && overview.historical_rows > 0);
  const navContent = <div className="space-y-1">
    {nav.map(([label,Icon])=><button key={label} onClick={()=>{setPage(label);setMobileOpen(false);}}
      className={`nav-item w-full text-left ${page===label?"active":"hover:bg-white"}`}>
      <Icon size={17}/><span>{label}</span>
    </button>)}
  </div>;

  return <div className="min-h-screen bg-paper text-ink">
    <header className="sticky top-0 z-30 flex h-[68px] items-center justify-between border-b-2 border-ink bg-paper px-4 md:px-7">
      <div className="flex items-center gap-3">
        <button className="btn bg-yellow p-2 md:hidden" onClick={()=>setMobileOpen(!mobileOpen)}>{mobileOpen?<X size={18}/>:<Menu size={18}/>}</button>
        <div className="flex h-9 w-9 items-center justify-center border-2 border-ink bg-yellow font-black shadow-brutal-sm">F</div>
        <div><div className="text-lg font-black tracking-tight">FORECOVE</div><div className="text-[9px] font-bold tracking-[.2em] text-neutral-500">DEMAND INTELLIGENCE CONTROL TOWER</div></div>
      </div>
      <div className="flex items-center gap-3">
        <span className="hidden text-xs font-bold text-neutral-500 sm:block">LOCAL ANALYTICS WORKSPACE</span>
        <span className={`border-2 border-ink px-2 py-1 text-[10px] font-black ${isReady?"bg-lime":"bg-yellow"}`}>{isReady?"DATA CONNECTED":"SETUP REQUIRED"}</span>
        <button className="btn bg-white p-2" onClick={loadOverview} title="Refresh"><RefreshCw size={16}/></button>
      </div>
    </header>

    <div className="mx-auto flex max-w-[1600px]">
      <aside className="hidden w-[245px] shrink-0 border-r-2 border-ink p-4 lg:block">
        <div className="mb-4 text-[10px] font-black tracking-[.2em] text-neutral-500">WORKSPACE</div>
        {navContent}
        <div className="mt-8 card bg-yellow p-3">
          <div className="flex items-center gap-2 text-xs font-black"><Boxes size={16}/> DATA COVERAGE</div>
          <p className="mt-2 text-xs leading-5">{overview?.sku_count ?? "—"} SKUs · {overview?.product_family_count ?? "—"} families · {overview?.region_count ?? "—"} regions</p>
          <p className="mt-2 text-[10px] text-neutral-600">Forecast horizon: Nov 2026 – May 2028</p>
        </div>
        <div className="mt-5 text-[10px] font-semibold text-neutral-500">FORECOVE · PHASE 2</div>
      </aside>

      {mobileOpen && <div className="fixed inset-0 z-40 bg-black/30 lg:hidden" onClick={()=>setMobileOpen(false)}>
        <div className="h-full w-[280px] border-r-2 border-ink bg-paper p-4" onClick={e=>e.stopPropagation()}>
          <div className="mb-4 flex justify-between font-black">NAVIGATION <button onClick={()=>setMobileOpen(false)}><X/></button></div>{navContent}
        </div>
      </div>}

      <main className="min-w-0 flex-1 p-4 md:p-7">
        <nav className="mb-5 flex gap-1 overflow-x-auto pb-2 lg:hidden" aria-label="Workspace navigation">
          {nav.map(([label,Icon])=><button key={label} onClick={()=>setPage(label)}
            className={`nav-item shrink-0 whitespace-nowrap ${page===label?"active":"border-2 border-ink bg-white"}`}>
            <Icon size={16}/><span>{label}</span>
          </button>)}
        </nav>
        <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
          <div><div className="mb-1 text-[10px] font-black tracking-[.2em] text-neutral-500">FORECOVE / {page.toUpperCase()}</div>
            <h1 className="text-3xl font-black tracking-tight md:text-4xl">{page}</h1>
            <p className="mt-1 text-sm text-neutral-600">Demand visibility, forecast intelligence and planning decisions.</p>
          </div>
          <div className="border-2 border-ink bg-white px-3 py-2 text-xs font-bold shadow-brutal-sm">DATA THROUGH OCT 2026</div>
        </div>

        {page==="Overview" ? <OverviewPage onNavigate={setPage}/>
          : page==="Forecast & Accuracy" ? <V3Analytics/>
          : <WorkspacePage page={page as Parameters<typeof WorkspacePage>[0]["page"]} onNavigate={setPage}/>}
        <footer className="mt-8 flex flex-wrap justify-between gap-2 border-t-2 border-ink pt-4 text-[10px] font-bold text-neutral-500"><span>FORECOVE © 2026</span><span>AI DEMAND INTELLIGENCE · MKS HACKATHON PHASE 2</span></footer>
      </main>
    </div>
  </div>;
}
