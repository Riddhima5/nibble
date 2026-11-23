import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { forModel, imageFile, jsonResponse } from "../test/fixtures";
import type { ModelsResponse } from "../types/api";
import { ComparePage } from "./ComparePage";

const models: ModelsResponse = {
  metrics_source: "weights/metrics.json",
  models: [
    {
      key: "unet",
      name: "U-Net (baseline)",
      description: "",
      params: 31_044_328,
      input_size: 512,
      demo_mode: true,
      metrics: { miou: 0.281, pixel_acc: 0.742, avg_inference_ms: null },
      runtime_avg_inference_ms: 95,
    },
    {
      key: "attention_unet",
      name: "Attention U-Net",
      description: "",
      params: 24_586_228,
      input_size: 512,
      demo_mode: true,
      metrics: { miou: 0.364, pixel_acc: 0.801, avg_inference_ms: 120 },
      runtime_avg_inference_ms: null,
    },
    {
      key: "deeplabv3plus",
      name: "DeepLabV3+",
      description: "",
      params: 22_463_928,
      input_size: 512,
      demo_mode: true,
      metrics: { miou: null, pixel_acc: null, avg_inference_ms: null },
      runtime_avg_inference_ms: null,
    },
  ],
};

function mockApi() {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input);
    if (url.endsWith("/api/models")) return jsonResponse(models);
    if (url.endsWith("/api/compare")) {
      return jsonResponse({
        total_ms: 400,
        results: [
          forModel("unet", 410, 95),
          forModel("attention_unet", 455, 120),
          forModel("deeplabv3plus", 470, 140),
        ],
      });
    }
    throw new Error(`unexpected ${url}`);
  });
}

describe("ComparePage", () => {
  it("shows the metrics table from /api/models", async () => {
    mockApi();
    render(
      <MemoryRouter>
        <ComparePage />
      </MemoryRouter>,
    );
    const table = await screen.findByRole("table", { name: /model metrics/i });
    const rows = within(table).getAllByRole("row");
    expect(rows).toHaveLength(4);
    expect(rows[1]).toHaveTextContent("28.1%");
    expect(rows[1]).toHaveTextContent("31.0M");
    expect(rows[1]).toHaveTextContent("95 ms");
    expect(rows[2]).toHaveTextContent("120 ms");
    expect(rows[3]).toHaveTextContent("—");
  });

  it("runs all three models and renders three results", async () => {
    const fetchMock = mockApi();
    render(
      <MemoryRouter>
        <ComparePage />
      </MemoryRouter>,
    );
    await userEvent.upload(screen.getByLabelText("Upload a food photo"), imageFile());
    await userEvent.click(screen.getByRole("button", { name: /compare all three/i }));

    const totals = await screen.findAllByTestId("compare-total");
    expect(totals.map((t) => t.textContent)).toEqual(["410 kcal", "455 kcal", "470 kcal"]);
    for (const name of ["U-Net", "Attention U-Net", "DeepLabV3+"]) {
      expect(screen.getByRole("heading", { level: 3, name })).toBeInTheDocument();
    }
    expect(screen.getByText("140")).toBeInTheDocument(); // DeepLabV3+ inference ms
    expect(screen.getByText(/demo mode — trained weights not loaded/i)).toBeInTheDocument();
    expect(fetchMock.mock.calls.some(([u]) => String(u).endsWith("/api/compare"))).toBe(true);
  });
});
