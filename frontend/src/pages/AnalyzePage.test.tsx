import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { ResultsView } from "../components/ResultsView";
import { toView } from "../lib/analysis";
import { imageFile, jsonResponse, mockPrediction } from "../test/fixtures";
import { AnalyzePage } from "./AnalyzePage";

function renderPage() {
  return render(
    <MemoryRouter>
      <AnalyzePage />
    </MemoryRouter>,
  );
}

describe("ResultsView", () => {
  it("renders the items table, total and legend from an API response", () => {
    render(<ResultsView view={toView(mockPrediction(), "blob:photo")} />);

    expect(screen.getByTestId("total-kcal")).toHaveTextContent("303");
    const table = screen.getByRole("table");
    const rows = within(table).getAllByRole("row");
    expect(rows).toHaveLength(3); // header + 2 items
    expect(within(rows[1]).getByRole("rowheader")).toHaveTextContent("Rice");
    expect(rows[1]).toHaveTextContent("~180 g");
    expect(rows[1]).toHaveTextContent("234");
    expect(rows[1]).toHaveTextContent("87%");
    expect(rows[2]).toHaveTextContent("Sauce");

    const legend = screen.getByRole("list", { name: /detected foods/i });
    expect(within(legend).getAllByRole("button")).toHaveLength(2);
    expect(screen.getByRole("img", { name: /overlay showing rice, sauce/i })).toBeInTheDocument();
    expect(screen.queryByText(/demo mode/i)).not.toBeInTheDocument();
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
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(jsonResponse(mockPrediction({ model: "unet" })));
    renderPage();

    expect(screen.getByRole("heading", { name: "Nibble" })).toBeInTheDocument();
    expect(screen.getByText("Know what you eat")).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /deeplabv3\+/i })).toBeChecked();

    await userEvent.upload(screen.getByLabelText("Upload a food photo"), imageFile());
    await userEvent.click(screen.getByRole("radio", { name: /^u-net/i }));
    await userEvent.click(screen.getByRole("button", { name: /analyze/i }));

    expect(await screen.findByTestId("total-kcal")).toHaveTextContent("303");
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toMatch(/\/api\/predict$/);
    const body = (init as RequestInit).body as FormData;
    expect(body.get("model")).toBe("unet");
    expect(body.get("plate_diameter_cm")).toBeNull();
  });

  it("asks for a photo before analyzing", async () => {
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
  });

  it("shows the server's message for a rejected upload", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ detail: "Image is too large. The limit is 10 MB." }, 413),
    );
    renderPage();
    await userEvent.upload(screen.getByLabelText("Upload a food photo"), imageFile());
    await userEvent.click(screen.getByRole("button", { name: /analyze/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/too large/i);
  });
});
