import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { DEMO_SAMPLES, SAMPLE_BADGE } from "../lib/demo";
import { AnalyzePage } from "../pages/AnalyzePage";
import { ComparePage } from "../pages/ComparePage";
import { forModel, jsonResponse, mockPrediction } from "../test/fixtures";
import { DemoPicker } from "./DemoPicker";

/** fetch mock: sample photos, /api/predict, /api/compare and the metadata endpoints. */
function mockApi() {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input);
    if (url.includes("/demo/")) {
      return new Response(new Blob([new Uint8Array([0xff, 0xd8, 0xff])], { type: "image/jpeg" }));
    }
    if (url.endsWith("/api/predict")) return jsonResponse(mockPrediction());
    if (url.endsWith("/api/compare")) {
      return jsonResponse({
        total_ms: 300,
        results: [
          forModel("unet", 400, 90),
          forModel("attention_unet", 420, 110),
          forModel("deeplabv3plus", 450, 130),
        ],
      });
    }
    if (url.endsWith("/api/models")) {
      return jsonResponse({ models: [], metrics_source: null, recommended_model: "deeplabv3plus" });
    }
    if (url.endsWith("/api/foods")) return jsonResponse([]);
    throw new Error(`unexpected ${url}`);
  });
}

const calls = (fetchMock: ReturnType<typeof mockApi>, end: string) =>
  fetchMock.mock.calls.filter(([u]) => String(u).endsWith(end));

describe("DemoPicker", () => {
  it("reveals every sample photo with its label when 'Try a demo' is clicked", async () => {
    const onPick = vi.fn();
    render(<DemoPicker onPick={onPick} />);
    const button = screen.getByRole("button", { name: /try a demo/i });
    expect(button).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("list", { name: /sample photos/i })).not.toBeInTheDocument();

    await userEvent.click(button);
    expect(button).toHaveAttribute("aria-expanded", "true");
    const list = screen.getByRole("list", { name: /sample photos/i });
    const thumbs = within(list).getAllByRole("button");
    expect(thumbs).toHaveLength(DEMO_SAMPLES.length);
    expect(DEMO_SAMPLES).toHaveLength(7);
    DEMO_SAMPLES.forEach((s, i) => {
      expect(thumbs[i]).toHaveTextContent(s.label);
      expect(within(thumbs[i]).getByRole("img")).toHaveAttribute("src", s.src);
      expect(within(thumbs[i]).getByRole("img")).toHaveAccessibleName(`Sample photo: ${s.label}`);
    });

    await userEvent.click(thumbs[2]);
    expect(onPick).toHaveBeenCalledWith(DEMO_SAMPLES[2]);
  });

  it("is disabled while an analysis is running", () => {
    render(<DemoPicker onPick={vi.fn()} disabled />);
    expect(screen.getByRole("button", { name: /try a demo/i })).toBeDisabled();
  });
});

describe("Try a demo on the Analyze page", () => {
  it("runs the sample through /api/predict live every time and shows the badge", async () => {
    const fetchMock = mockApi();
    render(
      <MemoryRouter>
        <AnalyzePage />
      </MemoryRouter>,
    );
    await userEvent.click(screen.getByRole("button", { name: /try a demo/i }));
    const thumbs = within(screen.getByRole("list", { name: /sample photos/i })).getAllByRole(
      "button",
    );
    await userEvent.click(thumbs[0]);

    expect(await screen.findByTestId("total-kcal")).toBeInTheDocument();
    expect(screen.getByText(new RegExp(SAMPLE_BADGE))).toHaveTextContent(DEMO_SAMPLES[0].label);
    expect(fetchMock.mock.calls.some(([u]) => String(u) === DEMO_SAMPLES[0].src)).toBe(true);
    const [[, init]] = calls(fetchMock, "/api/predict");
    const body = (init as RequestInit).body as FormData;
    expect((body.get("file") as File).name).toBe("demo1.jpg");
    expect(body.get("model")).toBe("deeplabv3plus"); // same model selector as uploads

    // clicking the same sample again calls the model again (no cached result)
    await userEvent.click(thumbs[0]);
    await screen.findByTestId("total-kcal");
    expect(calls(fetchMock, "/api/predict")).toHaveLength(2);
  });

  it("drops the badge when the user uploads their own photo", async () => {
    mockApi();
    render(
      <MemoryRouter>
        <AnalyzePage />
      </MemoryRouter>,
    );
    await userEvent.click(screen.getByRole("button", { name: /try a demo/i }));
    await userEvent.click(
      within(screen.getByRole("list", { name: /sample photos/i })).getAllByRole("button")[1],
    );
    await screen.findByText(new RegExp(SAMPLE_BADGE));

    const own = new File([new Uint8Array(10)], "mine.jpg", { type: "image/jpeg" });
    await userEvent.upload(screen.getByLabelText("Upload a food photo"), own);
    await userEvent.click(screen.getByRole("button", { name: /^.*analyze$/i }));
    await screen.findByTestId("total-kcal");
    expect(screen.queryByText(new RegExp(SAMPLE_BADGE))).not.toBeInTheDocument();
  });
});

describe("Try a demo on the Compare page", () => {
  it("compares all three models on a sample in one click", async () => {
    const fetchMock = mockApi();
    render(
      <MemoryRouter>
        <ComparePage />
      </MemoryRouter>,
    );
    await userEvent.click(screen.getByRole("button", { name: /try a demo/i }));
    await userEvent.click(
      within(screen.getByRole("list", { name: /sample photos/i })).getAllByRole("button")[3],
    );

    expect(await screen.findAllByTestId("compare-total")).toHaveLength(3);
    expect(screen.getByText(new RegExp(SAMPLE_BADGE))).toHaveTextContent(DEMO_SAMPLES[3].label);
    const [[, init]] = calls(fetchMock, "/api/compare");
    expect(((init as RequestInit).body as FormData).get("file")).toHaveProperty(
      "name",
      "demo4.jpg",
    );
  });
});
