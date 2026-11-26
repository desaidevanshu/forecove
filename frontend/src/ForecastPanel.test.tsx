// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import ForecastPanel from "./ForecastPanel";
import {
  fetchForecastOptions,
  ForecastOptions,
  ForecastRequest,
  ForecastResult,
  generateForecast,
} from "./forecastApi";

class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}

Object.defineProperty(globalThis, "ResizeObserver", {
  configurable: true,
  value: ResizeObserverStub,
});

vi.mock("./forecastApi", () => ({
  fetchForecastOptions: vi.fn(),
  generateForecast: vi.fn(),
  forecastErrorMessage: (error: unknown) =>
    error instanceof Error ? error.message : "Forecast request failed.",
}));

const options: ForecastOptions = {
  sku_ids: ["SKU-1", "SKU-2"],
  regions: ["North America", "India"],
  sku_regions: [
    { sku: "SKU-1", region: "North America" },
    { sku: "SKU-2", region: "India" },
  ],
  months: ["2026-11", "2026-12", "2027-01"],
  max_horizon_months: 3,
  models: ["SegmentAwareEnsemble", "CatBoost", "LightGBM", "XGBoost", "LSTM"],
};

const result: ForecastResult = {
  sku: "SKU-1",
  region: "North America",
  selected_model: "SegmentAwareEnsemble",
  forecast_period: {
    start_month: "2026-11",
    end_month: "2027-01",
    horizon_months: 3,
  },
  summary: {
    total_forecast_quantity: 60,
    average_monthly_quantity: 20,
  },
  forecasts: [
    { sku: "SKU-1", region: "North America", month: "2026-11", forecast_quantity: 10, selected_model: "SegmentAwareEnsemble" },
    { sku: "SKU-1", region: "North America", month: "2026-12", forecast_quantity: 20, selected_model: "SegmentAwareEnsemble" },
    { sku: "SKU-1", region: "North America", month: "2027-01", forecast_quantity: 30, selected_model: "SegmentAwareEnsemble" },
  ],
};

async function renderWithOptions() {
  vi.mocked(fetchForecastOptions).mockResolvedValue(options);
  const view = render(<ForecastPanel/>);
  await screen.findByRole("button", { name: "GENERATE FORECAST" });
  return view;
}

describe("V3 forecast panel", () => {
  afterEach(() => cleanup());

  beforeEach(() => {
    vi.clearAllMocks();
    const values = new Map<string, string>();
    Object.defineProperty(window, "localStorage", {
      configurable: true,
      value: {
        getItem: (key: string) => values.get(key) ?? null,
        setItem: (key: string, value: string) => { values.set(key, value); },
      },
    });
  });

  it("shows loading and empty states before a forecast is generated", async () => {
    let resolveOptions!: (value: ForecastOptions) => void;
    vi.mocked(fetchForecastOptions).mockReturnValue(new Promise(resolve => {
      resolveOptions = resolve;
    }));
    render(<ForecastPanel/>);
    expect(screen.getByRole("status").textContent).toContain("Loading forecast options");
    resolveOptions(options);
    expect(await screen.findByText(/Choose a SKU, region/)).toBeTruthy();
  });

  it("defaults to SegmentAwareEnsemble and charts and tables the same response values", async () => {
    await renderWithOptions();
    vi.mocked(generateForecast).mockResolvedValue(result);
    expect((screen.getByLabelText("Forecast model") as HTMLSelectElement).value)
      .toBe("SegmentAwareEnsemble");
    fireEvent.click(screen.getByRole("button", { name: "GENERATE FORECAST" }));

    await screen.findByTestId("selected-model");
    expect(await screen.findByRole("region", { name: "Forecast explanation" })).toBeTruthy();
    expect(screen.getByText("2026-11–2027-01")).toBeTruthy();
    expect(screen.getByText("SegmentAwareEnsemble (returned by the forecast API)")).toBeTruthy();
    expect(screen.getByText(/Cleaned monthly Demand_Observed history/)).toBeTruthy();
    expect(generateForecast).toHaveBeenCalledWith({
      sku: "SKU-1",
      region: "North America",
      start_month: "2026-11",
      horizon_months: 3,
      selected_model: "SegmentAwareEnsemble",
    } satisfies ForecastRequest);
    const chartRows = JSON.parse(screen.getByTestId("forecast-chart").getAttribute("data-values") ?? "[]");
    const tableRows = screen.getAllByTestId("forecast-row").map(row => ({
      month: row.children[0].textContent,
      forecast_quantity: Number(row.getAttribute("data-forecast-quantity")),
    }));
    expect(chartRows).toEqual(tableRows);
  });

  it("uses an explicitly selected supported model", async () => {
    await renderWithOptions();
    vi.mocked(generateForecast).mockResolvedValue({
      ...result,
      selected_model: "XGBoost",
      forecasts: result.forecasts.map(row => ({ ...row, selected_model: "XGBoost" })),
    });
    fireEvent.change(screen.getByLabelText("Forecast model"), { target: { value: "XGBoost" } });
    fireEvent.click(screen.getByRole("button", { name: "GENERATE FORECAST" }));
    await screen.findByTestId("selected-model");
    expect(generateForecast).toHaveBeenCalledWith(expect.objectContaining({
      selected_model: "XGBoost",
    }));
  });

  it("prevents duplicate submissions and reports request failures", async () => {
    await renderWithOptions();
    let resolveForecast!: (value: ForecastResult) => void;
    vi.mocked(generateForecast).mockReturnValue(new Promise(resolve => {
      resolveForecast = resolve;
    }));
    const button = screen.getByRole("button", { name: "GENERATE FORECAST" });
    fireEvent.click(button);
    fireEvent.click(button);
    expect(generateForecast).toHaveBeenCalledTimes(1);
    expect(await screen.findByRole("status")).toBeTruthy();
    resolveForecast(result);
    await screen.findByTestId("selected-model");

    vi.mocked(generateForecast).mockRejectedValueOnce(new Error("Model artifact is missing."));
    fireEvent.click(screen.getByRole("button", { name: "GENERATE FORECAST" }));
    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.getByRole("alert").textContent).toContain("Model artifact is missing");
    expect(generateForecast).toHaveBeenCalledTimes(2);
  });
});
