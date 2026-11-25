import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { ResultsView } from "../components/ResultsView";
import { toView } from "../lib/analysis";
import { imageFile, jsonResponse, mockPrediction } from "../test/fixtures";
import type { ModelKey } from "../types/api";
import { FOODS } from "../lib/labels.test";
import { AnalyzePage } from "./AnalyzePage";

function renderPage() {
  return render(
    <MemoryRouter>
      <AnalyzePage />
    </MemoryRouter>,
  );
}

/** Route fetch by URL; every call gets a fresh Response. */
function mockApi({
  predict = () => jsonResponse(mockPrediction({ model: "unet" })),
  recommended = "deeplabv3plus" as ModelKey,
}: { predict?: () => Response; recommended?: ModelKey } = {}) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input);
    if (url.endsWith("/api/models")) {
      return jsonResponse({ models: [], metrics_source: null, recommended_model: recommended });
    }
    if (url.endsWith("/api/predict")) return predict();
    if (url.endsWith("/api/foods")) return jsonResponse(FOODS);
    throw new Error(`unexpected ${url}`);
  });
}

const predictCalls = (fetchMock: ReturnType<typeof mockApi>) =>
  fetchMock.mock.calls.filter(([u]) => String(u).endsWith("/api/predict"));

describe("ResultsView", () => {
  it("renders plate share, grams, kcal and confidence per item", () => {
    render(<ResultsView view={toView(mockPrediction(), "blob:photo")} />);

    const table = screen.getByRole("table");
    expect(within(table).queryByText(/area/i)).not.toBeInTheDocument();
    expect(within(table).getByRole("columnheader", { name: /plate share/i })).toBeInTheDocument();
    const rows = within(table).getAllByRole("row");
    expect(rows).toHaveLength(4); // header + 3 items
    expect(within(rows[1]).getByRole("rowheader")).toHaveTextContent("Rice");
    // rice covers 0.31 of the photo; all detected food covers 0.31 + 0.12 + 0.07 = 0.50
    expect(rows[1]).toHaveTextContent("62%");
    expect(rows[1]).toHaveTextContent("~180 g");
    expect(rows[1]).toHaveTextContent("234");
    expect(rows[1]).toHaveTextContent("87%");
    expect(rows[2]).toHaveTextContent("Sauce");

    const legend = screen.getByRole("list", { name: /detected foods/i });
    expect(within(legend).getAllByRole("button")).toHaveLength(3);
    expect(screen.queryByText(/demo mode/i)).not.toBeInTheDocument();
  });

  it("greys out uncertain items and leaves them out of the total by default", async () => {
    render(<ResultsView view={toView(mockPrediction(), "blob:photo")} />);
    const eggRow = screen.getByRole("row", { name: /egg/i });
    expect(eggRow).toHaveAttribute("data-uncertain", "true");
    expect(within(eggRow).getByText("uncertain")).toBeInTheDocument();
    expect(within(eggRow).getByText(/not counted/i)).toBeInTheDocument();
    expect(screen.getByRole("row", { name: /rice/i })).not.toHaveAttribute("data-uncertain");

    // 234 + 69 (egg's 48 kcal excluded)
    expect(screen.getByTestId("total-kcal")).toHaveTextContent("303");
    expect(screen.getByText(/1 uncertain not counted/i)).toBeInTheDocument();

    const toggle = screen.getByRole("checkbox", { name: /include uncertain items/i });
    expect(toggle).not.toBeChecked();
    await userEvent.click(toggle);
    expect(screen.getByTestId("total-kcal")).toHaveTextContent("351");
    expect(within(eggRow).queryByText(/not counted/i)).not.toBeInTheDocument();
  });

  it("has no uncertainty toggle when every item is confident", () => {
    const prediction = mockPrediction();
    prediction.items = prediction.items.filter((it) => it.confidence >= 0.3);
    render(<ResultsView view={toView(prediction, "blob:photo")} />);
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
    expect(screen.queryByText("uncertain")).not.toBeInTheDocument();
  });

  it("shows the FoodSeg103 coverage note", () => {
    render(<ResultsView view={toView(mockPrediction(), "blob:photo")} />);
    expect(
      screen.getByText(
        "Nibble is trained on FoodSeg103, which covers mostly Western and East Asian dishes. " +
          "Results on Indian dishes may be inaccurate.",
      ),
    ).toBeInTheDocument();
  });

  it("lets the user correct a label, which updates grams, kcal and the total", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse(FOODS));
    const prediction = mockPrediction();
    prediction.items[0] = {
      ...prediction.items[0],
      ambiguous: true,
      label_probability: 0.32,
      alternatives: [
        {
          class_id: 70,
          name: "potato",
          category: "vegetable",
          probability: 0.23,
          est_grams: 140,
          kcal_per_100g: 87,
          est_kcal: 122,
        },
      ],
    };
    render(<ResultsView view={toView(prediction, "blob:photo")} />);

    const riceRow = screen.getByRole("row", { name: /rice/i });
    expect(within(riceRow).getByText("check label")).toBeInTheDocument();
    const select = within(riceRow).getByRole("combobox", { name: /model said rice/i });
    expect(within(select).getByRole("option", { name: "Rice (32%)" })).toBeInTheDocument();
    expect(within(select).getByRole("option", { name: "Potato (23%)" })).toBeInTheDocument();
    expect(screen.getByTestId("total-kcal")).toHaveTextContent("303"); // 234 + 69

    // a suggested alternative: the server's numbers are used
    await userEvent.selectOptions(select, "70");
    expect(within(riceRow).getByText(/changed from rice/i)).toBeInTheDocument();
    expect(within(riceRow).queryByText("check label")).not.toBeInTheDocument();
    expect(riceRow).toHaveTextContent("~140 g");
    expect(screen.getByTestId("total-kcal")).toHaveTextContent("191"); // 122 + 69
    expect(screen.getByRole("button", { name: "Potato" })).toBeInTheDocument(); // legend

    // any other food (loaded from /api/foods): portion recomputed in the browser
    await within(select).findByRole("option", { name: "Sausage" });
    await userEvent.selectOptions(select, "49");
    expect(riceRow).toHaveTextContent("Sausage");

    // not food: removed from the total
    await userEvent.selectOptions(select, "remove");
    expect(riceRow).toHaveAttribute("data-removed", "true");
    expect(within(riceRow).getByText("not food")).toBeInTheDocument();
    expect(screen.getByTestId("total-kcal")).toHaveTextContent("69");
  }, 20_000); // many interactions on a ~105-option list

  it("reports label changes so they can be saved", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse(FOODS));
    const onItemsChange = vi.fn();
    render(
      <ResultsView view={toView(mockPrediction(), "blob:photo")} onItemsChange={onItemsChange} />,
    );
    const select = within(screen.getByRole("row", { name: /sauce/i })).getByRole("combobox");
    await userEvent.selectOptions(select, "remove");
    expect(onItemsChange).toHaveBeenCalledTimes(1);
    const items = onItemsChange.mock.calls[0][0];
    expect(items.find((it: { name: string }) => it.name === "sauce").user_label).toBe("removed");
  });

  it("highlights a class when its legend chip is hovered", async () => {
    render(<ResultsView view={toView(mockPrediction(), "blob:photo")} />);
    const chip = screen.getByRole("button", { name: "Rice" });
    await userEvent.hover(chip);
    expect(chip).toHaveAttribute("aria-pressed", "true");
    await userEvent.unhover(chip);
    expect(chip).toHaveAttribute("aria-pressed", "false");
  });

  it("lists the assumptions", () => {
    render(<ResultsView view={toView(mockPrediction(), "blob:photo")} />);
    expect(screen.getByText(/how we estimated this/i)).toBeInTheDocument();
    expect(screen.getByText(/assumed to be 26 cm/)).toBeInTheDocument();
  });

  it("shows the demo banner and the no-food message", () => {
    render(
      <ResultsView
        view={toView(mockPrediction({ items: [], total_kcal: 0, demo_mode: true }), "blob:x")}
      />,
    );
    expect(screen.getByText(/demo mode — trained weights not loaded/i)).toBeInTheDocument();
    expect(screen.getByText(/no food spotted on this plate/i)).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });
});

describe("AnalyzePage", () => {
  it("uploads, calls /api/predict with the chosen model and shows results", async () => {
    const fetchMock = mockApi();
    renderPage();

    expect(screen.getByRole("heading", { name: "Nibble" })).toBeInTheDocument();
    expect(screen.getByText("Know what you eat")).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /deeplabv3\+/i })).toBeChecked();

    await userEvent.upload(screen.getByLabelText("Upload a food photo"), imageFile());
    await userEvent.click(screen.getByRole("radio", { name: /^u-net/i }));
    await userEvent.click(screen.getByRole("button", { name: /analyze/i }));

    expect(await screen.findByTestId("total-kcal")).toHaveTextContent("303");
    const [[url, init]] = predictCalls(fetchMock);
    expect(String(url)).toMatch(/\/api\/predict$/);
    const body = (init as RequestInit).body as FormData;
    expect(body.get("model")).toBe("unet");
    expect(body.get("plate_diameter_cm")).toBeNull();
  });

  it("defaults to the model with the best test mIoU", async () => {
    const fetchMock = mockApi({ recommended: "attention_unet" });
    renderPage();
    const attention = screen.getByRole("radio", { name: /attention u-net/i });
    await waitFor(() => expect(attention).toBeChecked());
    expect(screen.getByText("Best mIoU")).toBeInTheDocument();

    await userEvent.upload(screen.getByLabelText("Upload a food photo"), imageFile());
    await userEvent.click(screen.getByRole("button", { name: /analyze/i }));
    await screen.findByTestId("total-kcal");
    const body = (predictCalls(fetchMock)[0][1] as RequestInit).body as FormData;
    expect(body.get("model")).toBe("attention_unet");
  });

  it("keeps the user's choice if they pick a model before metrics arrive", async () => {
    let release: (r: Response) => void = () => undefined;
    vi.spyOn(globalThis, "fetch").mockImplementation((input) =>
      String(input).endsWith("/api/models")
        ? new Promise<Response>((resolve) => (release = resolve))
        : Promise.resolve(jsonResponse(mockPrediction())),
    );
    renderPage();
    await userEvent.click(screen.getByRole("radio", { name: /^u-net/i }));
    release(jsonResponse({ models: [], metrics_source: null, recommended_model: "deeplabv3plus" }));
    await screen.findByText("Best mIoU");
    expect(screen.getByRole("radio", { name: /^u-net/i })).toBeChecked();
  });

  it("asks for a photo before analyzing", async () => {
    mockApi();
    renderPage();
    await userEvent.click(screen.getByRole("button", { name: /analyze/i }));
    expect(screen.getByRole("alert")).toHaveTextContent(/pick a photo first/i);
  });

  it("shows a friendly error when the server is down", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("Failed to fetch"));
    renderPage();
    await userEvent.upload(screen.getByLabelText("Upload a food photo"), imageFile());
    await userEvent.click(screen.getByRole("button", { name: /analyze/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/couldn't reach the nibble server/i);
    expect(screen.getByRole("radio", { name: /deeplabv3\+/i })).toBeChecked(); // built-in default
  });

  it("shows the server's message for a rejected upload", async () => {
    mockApi({
      predict: () => jsonResponse({ detail: "Image is too large. The limit is 10 MB." }, 413),
    });
    renderPage();
    await userEvent.upload(screen.getByLabelText("Upload a food photo"), imageFile());
    await userEvent.click(screen.getByRole("button", { name: /analyze/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/too large/i);
  });
});
