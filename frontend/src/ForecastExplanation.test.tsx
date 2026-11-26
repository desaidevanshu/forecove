// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import ForecastExplanation from "./ForecastExplanation";

const props = {
  pageKey: "explanation-test",
  period: "2026-11–2027-01",
  model: "SegmentAwareEnsemble",
  whatGoesIn: ["Cleaned SKU-region demand history."],
  howItWorks: ["Combines predictions using saved segment weights."],
  howToRead: ["Each point is a monthly quantity."],
  limitations: ["No calibrated intervals are returned."],
};

describe("forecast explanation", () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  beforeEach(() => {
    const values = new Map<string, string>();
    Object.defineProperty(window, "localStorage", {
      configurable: true,
      value: {
        getItem: (key: string) => values.get(key) ?? null,
        setItem: (key: string, value: string) => { values.set(key, value); },
      },
    });
  });

  it("shows on first visit, persists dismissal, and can be reopened", async () => {
    const view = render(<ForecastExplanation {...props}/>);
    expect(await screen.findByRole("region", { name: "Forecast explanation" })).toBeTruthy();
    expect(screen.getByText("2026-11–2027-01")).toBeTruthy();
    expect(screen.getByText("SegmentAwareEnsemble")).toBeTruthy();
    expect(screen.getByText("Combines predictions using saved segment weights.")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Close forecast explanation" }));
    expect(screen.queryByRole("region", { name: "Forecast explanation" })).toBeNull();
    expect(window.localStorage.getItem("forecast-explanation-seen:explanation-test"))
      .toBe("true");

    fireEvent.click(screen.getByRole("button", { name: "How this forecast works" }));
    expect(screen.getByRole("region", { name: "Forecast explanation" })).toBeTruthy();
    const trigger = screen.getByRole("button", { name: "How this forecast works" });
    fireEvent.keyDown(trigger, { key: "Escape" });
    expect(screen.queryByRole("region", { name: "Forecast explanation" })).toBeNull();
    expect(document.activeElement).toBe(trigger);
    view.unmount();
    render(<ForecastExplanation {...props}/>);
    expect(screen.queryByRole("region", { name: "Forecast explanation" })).toBeNull();
  });

  it("keeps page-specific text and works when browser storage is unavailable", async () => {
    vi.spyOn(window.localStorage, "getItem").mockImplementation(() => {
      throw new Error("storage disabled");
    });
    vi.spyOn(window.localStorage, "setItem").mockImplementation(() => {
      throw new Error("storage disabled");
    });
    render(<ForecastExplanation {...props} pageKey="scenario-test"
      period={null} model="Sensitivity multiplier"
      howItWorks={["Applies the selected multiplier to the saved forecast total."]}/>);
    expect(await screen.findByRole("region", { name: "Forecast explanation" })).toBeTruthy();
    expect(screen.getByText("Applies the selected multiplier to the saved forecast total."))
      .toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Close forecast explanation" }));
    expect(screen.queryByRole("region", { name: "Forecast explanation" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "How this forecast works" }));
    expect(screen.getByRole("region", { name: "Forecast explanation" })).toBeTruthy();
  });
});
