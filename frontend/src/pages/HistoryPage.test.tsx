import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";
import { describe, expect, it } from "vitest";
import { HISTORY_KEY, type HistoryEntry } from "../hooks/useHistory";
import { toView } from "../lib/analysis";
import { mockPrediction } from "../test/fixtures";
import { HistoryPage } from "./HistoryPage";

function entry(id: string, kcal: number): HistoryEntry {
  const view = toView(mockPrediction({ total_kcal: kcal }), "data:image/jpeg;base64,xx");
  return {
    ...view,
    id,
    createdAt: "2026-11-20T12:30:00.000Z",
    model: "deeplabv3plus",
    totalKcal: kcal,
    thumb: "data:image/jpeg;base64,xx",
  };
}

function Where() {
  const loc = useLocation();
  return <p data-testid="where">{loc.pathname + loc.search}</p>;
}

function renderPage() {
  render(
    <MemoryRouter initialEntries={["/history"]}>
      <Routes>
        <Route path="/history" element={<HistoryPage />} />
        <Route path="/" element={<Where />} />
      </Routes>
    </MemoryRouter>,
  );
}

describe("HistoryPage", () => {
  it("shows an empty state", () => {
    renderPage();
    expect(screen.getByText(/nothing here yet/i)).toBeInTheDocument();
  });

  it("lists saved analyses and reopens one", async () => {
    localStorage.setItem(HISTORY_KEY, JSON.stringify([entry("a", 612), entry("b", 300)]));
    renderPage();
    expect(screen.getByRole("button", { name: /612 kcal/ })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /reopen .* 300 kcal/i }));
    expect(screen.getByTestId("where")).toHaveTextContent("/?entry=b");
  });

  it("clears history after confirmation", async () => {
    localStorage.setItem(HISTORY_KEY, JSON.stringify([entry("a", 612)]));
    renderPage();
    await userEvent.click(screen.getByRole("button", { name: "Clear history" }));
    await userEvent.click(screen.getByRole("button", { name: /tap again/i }));
    expect(screen.getByText(/nothing here yet/i)).toBeInTheDocument();
    expect(localStorage.getItem(HISTORY_KEY)).toBeNull();
  });
});
