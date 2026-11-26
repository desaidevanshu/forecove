import api from "./api";

export const forecastModels = [
  "SegmentAwareEnsemble",
  "SimpleAverage",
  "WeightedAverage",
  "CatBoost",
  "LightGBM",
  "XGBoost",
  "LSTM",
] as const;

export type ForecastModel = typeof forecastModels[number];

export type ForecastOptions = {
  sku_ids: string[];
  regions: string[];
  sku_regions: { sku: string; region: string }[];
  months: string[];
  max_horizon_months: number;
  models: ForecastModel[];
};

export type ForecastRequest = {
  sku: string;
  region: string;
  start_month: string;
  horizon_months: number;
  selected_model: ForecastModel;
};

export type ForecastRecord = {
  sku: string;
  region: string;
  month: string;
  forecast_quantity: number;
  selected_model: ForecastModel;
};

export type ForecastResult = {
  sku: string;
  region: string;
  selected_model: ForecastModel;
  forecast_period: {
    start_month: string;
    end_month: string;
    horizon_months: number;
  };
  summary: {
    total_forecast_quantity: number;
    average_monthly_quantity: number;
  };
  forecasts: ForecastRecord[];
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every(item => typeof item === "string");
}

export function parseForecastOptions(value: unknown): ForecastOptions {
  if (!isRecord(value)
    || !isStringArray(value.sku_ids)
    || !isStringArray(value.regions)
    || !isStringArray(value.months)
    || !Array.isArray(value.sku_regions)
    || !value.sku_regions.every(pair => isRecord(pair)
      && typeof pair.sku === "string" && typeof pair.region === "string")
    || !Array.isArray(value.models)
    || !value.models.every(model => forecastModels.includes(model as ForecastModel))
    || !forecastModels.includes("SegmentAwareEnsemble")
    || typeof value.max_horizon_months !== "number"
    || !Number.isInteger(value.max_horizon_months)
    || value.max_horizon_months < 1
    || !value.models.includes("SegmentAwareEnsemble")) {
    throw new Error("Forecast options response is invalid.");
  }
  return value as ForecastOptions;
}

export function parseForecastResult(value: unknown, request: ForecastRequest): ForecastResult {
  if (!isRecord(value) || !isRecord(value.forecast_period)
    || !isRecord(value.summary) || !Array.isArray(value.forecasts)) {
    throw new Error("Forecast response is invalid.");
  }
  if (value.sku !== request.sku || value.region !== request.region
    || value.selected_model !== request.selected_model) {
    throw new Error("Forecast response does not match the selected SKU, region, or model.");
  }
  const rows = value.forecasts as unknown[];
  if (rows.length !== request.horizon_months) {
    throw new Error("Forecast response does not contain the requested number of months.");
  }
  for (const row of rows) {
    if (!isRecord(row)
      || row.sku !== request.sku
      || row.region !== request.region
      || row.selected_model !== request.selected_model
      || typeof row.month !== "string"
      || !/^\d{4}-(0[1-9]|1[0-2])$/.test(row.month)
      || typeof row.forecast_quantity !== "number"
      || !Number.isFinite(row.forecast_quantity)
      || row.forecast_quantity < 0) {
      throw new Error("Forecast response contains an invalid forecast row.");
    }
  }
  if (typeof value.forecast_period.start_month !== "string"
    || typeof value.forecast_period.end_month !== "string"
    || value.forecast_period.horizon_months !== request.horizon_months
    || typeof value.summary.total_forecast_quantity !== "number"
    || !Number.isFinite(value.summary.total_forecast_quantity)
    || typeof value.summary.average_monthly_quantity !== "number"
    || !Number.isFinite(value.summary.average_monthly_quantity)) {
    throw new Error("Forecast response summary is invalid.");
  }
  return value as ForecastResult;
}

export async function fetchForecastOptions(sku?: string, region?: string): Promise<ForecastOptions> {
  const response = sku && region
    ? await api.get("/v3/forecast-options", { params: { sku, region } })
    : await api.get("/v3/forecast-options");
  return parseForecastOptions(response.data);
}

export async function generateForecast(request: ForecastRequest): Promise<ForecastResult> {
  const response = await api.post("/v3/forecasts/generate", request);
  return parseForecastResult(response.data, request);
}

export function forecastErrorMessage(error: unknown): string {
  if (isRecord(error) && isRecord(error.response) && isRecord(error.response.data)
    && typeof error.response.data.detail === "string") {
    return error.response.data.detail;
  }
  if (error instanceof Error) return error.message;
  return "Forecast request failed.";
}
