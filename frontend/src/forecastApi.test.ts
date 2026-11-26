import { beforeEach, describe, expect, it, vi } from "vitest";
import api from "./api";
import {
  fetchForecastOptions,
  ForecastRequest,
  generateForecast,
  parseForecastResult,
} from "./forecastApi";

vi.mock("./api", () => ({
  default: {
    get: vi.fn(),
    post: vi.fn(),
  },
}));

const request: ForecastRequest = {
  sku: "SKU-1",
  region: "North America",
  start_month: "2026-11",
  horizon_months: 2,
  selected_model: "SegmentAwareEnsemble",
};

const response = {
  sku: "SKU-1",
  region: "North America",
  selected_model: "SegmentAwareEnsemble",
  forecast_period: {
    start_month: "2026-11",
    end_month: "2026-12",
    horizon_months: 2,
  },
  summary: {
    total_forecast_quantity: 30,
    average_monthly_quantity: 15,
  },
  forecasts: [
    { sku: "SKU-1", region: "North America", month: "2026-11", forecast_quantity: 10, selected_model: "SegmentAwareEnsemble" },
    { sku: "SKU-1", region: "North America", month: "2026-12", forecast_quantity: 20, selected_model: "SegmentAwareEnsemble" },
  ],
};

describe("forecast API client", () => {
  beforeEach(() => vi.clearAllMocks());

  it("loads real forecast filter options", async () => {
    vi.mocked(api.get).mockResolvedValue({
      data: {
        sku_ids: ["SKU-1"],
        regions: ["North America"],
        sku_regions: [{ sku: "SKU-1", region: "North America" }],
        months: ["2026-11", "2026-12"],
        max_horizon_months: 2,
        models: ["SegmentAwareEnsemble"],
      },
    });

    await expect(fetchForecastOptions()).resolves.toMatchObject({
      sku_ids: ["SKU-1"],
      models: ["SegmentAwareEnsemble"],
    });
    expect(api.get).toHaveBeenCalledWith("/v3/forecast-options");
  });

  it("posts the selected filters and parses the structured response", async () => {
    vi.mocked(api.post).mockResolvedValue({ data: response });
    await expect(generateForecast(request)).resolves.toMatchObject(response);
    expect(api.post).toHaveBeenCalledWith("/v3/forecasts/generate", request);
  });

  it("rejects a response with a mismatched model or forecast quantity", () => {
    expect(() => parseForecastResult({
      ...response,
      selected_model: "CatBoost",
    }, request)).toThrow(/does not match/);
    expect(() => parseForecastResult({
      ...response,
      forecasts: [{ ...response.forecasts[0], forecast_quantity: -1 }, response.forecasts[1]],
    }, request)).toThrow(/invalid forecast row/);
  });
});
