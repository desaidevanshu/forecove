// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import api from "./api";
import { OverviewPage, WorkspacePage } from "./WorkspacePages";

vi.mock("./api", () => ({
  default: {
    get: vi.fn(),
    post: vi.fn(),
  },
}));

class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}

Object.defineProperty(globalThis, "ResizeObserver", {
  configurable: true,
  value: ResizeObserverStub,
});

function respond(data: unknown) {
  return Promise.resolve({ data });
}

describe("connected dashboard workspaces", () => {
  afterEach(() => cleanup());
  beforeEach(() => vi.clearAllMocks());

  it("loads real overview metrics and a chart from the existing timeseries route", async () => {
    vi.mocked(api.get).mockImplementation((path: string) => {
      if (path === "/overview") return respond({
        historical_rows: 12, historical_demand: 44, sku_count: 2,
        region_count: 6, product_family_count: 7, forecast_rows: 3,
        forecast_demand: 22, forecast_available: true,
      }) as never;
      if (path === "/timeseries") return respond([
        { Date: "2026-10", historical_demand: 10, historical_revenue: 700,
          forecast_demand: null, forecast_revenue: null },
        { Date: "2026-11", historical_demand: null, historical_revenue: null,
          forecast_demand: 22, forecast_revenue: 1540 },
      ]) as never;
      return respond([]) as never;
    });
    const navigate = vi.fn();
    render(<OverviewPage onNavigate={navigate}/>);
    expect(await screen.findByText("44")).toBeTruthy();
    expect(await screen.findByRole("region", { name: "Forecast explanation" })).toBeTruthy();
    expect(screen.getByText("2026-11–2026-11")).toBeTruthy();
    expect(screen.getByText("Not provided by this page's API.")).toBeTruthy();
    expect(screen.getByText(/saved final-submission artifact/)).toBeTruthy();
    const chart = await screen.findByTestId("overview-timeline");
    expect(JSON.parse(chart.getAttribute("data-values") ?? "[]")).toEqual([
      { Date: "2026-10", historical_demand: 10, historical_revenue: 700,
        forecast_demand: null, forecast_revenue: null },
      { Date: "2026-11", historical_demand: null, historical_revenue: null,
        forecast_demand: 22, forecast_revenue: 1540 },
    ]);
    expect(await screen.findByText("LIVE DATA")).toBeTruthy();
    expect(await screen.findByText(/Historical revenue uses reported Revenue_USD/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "OPEN FORECASTS" }));
    expect(navigate).toHaveBeenCalledWith("Forecast & Accuracy");
  });

  it("connects demand search filters to the existing demand endpoint", async () => {
    vi.mocked(api.get).mockImplementation((path: string) => path === "/demand"
      ? respond([{ Date: "2026-10", SKU_ID: "SKU-1", Region: "India",
        Product_Family: "Family A", Customer_Name: "Customer A",
        Demand_Observed: 7, Demand_Source: "observed" }]) as never
      : respond([]) as never);
    render(<WorkspacePage page="Demand Explorer" onNavigate={vi.fn()}/>);
    expect(await screen.findByText("SKU-1")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("SKU ID"), { target: { value: "SKU-1" } });
    fireEvent.change(screen.getByLabelText("Region"), { target: { value: "India" } });
    fireEvent.click(screen.getByRole("button", { name: "SEARCH DEMAND" }));
    await waitFor(() => expect(api.get).toHaveBeenLastCalledWith("/demand", {
      params: { limit: 20000, sku: "SKU-1", region: "India" },
    }));
    expect(await screen.findByText("Monthly demand trend")).toBeTruthy();
  });

  it("charts selectable macro indicators and keeps source rows collapsed", async () => {
    vi.mocked(api.get).mockImplementation((path: string) => path === "/macro"
      ? respond([
        { Date: "2026-09", ISM_Manufacturing_PMI: 50.2, Auto_Production_YoY_Pct: -0.015 },
        { Date: "2026-10", ISM_Manufacturing_PMI: 51.1, Auto_Production_YoY_Pct: 0.023 },
      ]) as never
      : respond([]) as never);
    render(<WorkspacePage page="Macro Intelligence" onNavigate={vi.fn()}/>);

    const chart = await screen.findByTestId("macro-indicator-chart");
    expect(JSON.parse(chart.getAttribute("data-values") ?? "[]")).toEqual([
      { Date: "2026-09", value: -0.015 },
      { Date: "2026-10", value: 0.023 },
    ]);
    const sourceDetails = screen.getByText(/View source observations/).closest("details");
    expect(sourceDetails?.open).toBe(false);

    fireEvent.change(screen.getByLabelText("Macro indicator"), {
      target: { value: "ISM_Manufacturing_PMI" },
    });
    await waitFor(() => expect(
      JSON.parse(screen.getByTestId("macro-indicator-chart").getAttribute("data-values") ?? "[]")
    ).toEqual([
      { Date: "2026-09", value: 50.2 },
      { Date: "2026-10", value: 51.1 },
    ]));
    fireEvent.click(screen.getByText(/View source observations/));
    expect(sourceDetails?.open).toBe(true);
    expect(await screen.findByRole("table")).toBeTruthy();
  });

  it("calculates scenarios using the existing scenario API", async () => {
    vi.mocked(api.post).mockResolvedValue({
      data: {
        baseline_units: 100,
        scenario_units: 150,
        multiplier: 1.5,
        note: "Sensitivity only",
      },
    } as never);
    render(<WorkspacePage page="Scenario Simulator" onNavigate={vi.fn()}/>);
    expect(screen.getByText(/This is a sensitivity calculation; it does not run the forecasting models again/))
      .toBeTruthy();
    fireEvent.change(screen.getByLabelText("Demand multiplier"), { target: { value: "1.5" } });
    fireEvent.click(screen.getByRole("button", { name: "SIMULATE SCENARIO" }));
    expect(await screen.findByText("150")).toBeTruthy();
    expect(screen.getAllByText("Sensitivity only").length).toBeGreaterThan(0);
    expect(api.post).toHaveBeenCalledWith("/scenarios/simulate", { demand_multiplier: 1.5 });
  });

  it("shows truthful API errors instead of placeholder module buttons", async () => {
    vi.mocked(api.get).mockRejectedValue({
      response: { data: { detail: "Calibrated prediction intervals are not available yet." } },
    });
    render(<WorkspacePage page="Forecast Confidence" onNavigate={vi.fn()}/>);
    expect(await screen.findByText("Calibrated intervals are not available.")).toBeTruthy();
    expect(screen.queryByText("Shared filters planned")).toBeNull();
  });

  it("loads procurement and lifecycle data from their existing routes", async () => {
    vi.mocked(api.get).mockImplementation((path: string) => {
      if (path === "/procurement") return respond([
        { SKU_ID: "SKU-1", Units_Sold_Forecast: 25 },
      ]) as never;
      if (path === "/lifecycle") return respond([
        { SKU_ID: "SKU-1", Product_Family: "Family A",
          Lifecycle_Status: "Active", Launch_Date: "2020-01" },
      ]) as never;
      return respond([]) as never;
    });
    const procurement = render(<WorkspacePage page="Procurement" onNavigate={vi.fn()}/>);
    expect(await screen.findByText("Highest forecast demand by SKU")).toBeTruthy();
    expect(screen.getAllByText("SKU-1").length).toBeGreaterThan(0);
    procurement.unmount();
    render(<WorkspacePage page="Lifecycle" onNavigate={vi.fn()}/>);
    expect(await screen.findByText("SKU lifecycle register")).toBeTruthy();
    expect(screen.getAllByText("Active").length).toBeGreaterThan(0);
  });
});
