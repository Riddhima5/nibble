import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ServerNotice } from "../components/DemoBanner";
import { jsonResponse } from "../test/fixtures";
import { HEALTH_RETRY_MS, HealthProvider } from "./useHealth";

const healthy = {
  status: "ok",
  device: "cpu",
  demo_mode: false,
  models: [],
};

describe("HealthProvider", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("keeps retrying while the server starts, then clears the notice by itself", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockRejectedValueOnce(new TypeError("connection refused"))
      .mockRejectedValueOnce(new TypeError("connection refused"))
      .mockResolvedValue(jsonResponse(healthy));

    render(
      <HealthProvider>
        <ServerNotice />
      </HealthProvider>,
    );
    await act(async () => {}); // first check fails
    expect(screen.getByText(/connecting to the nibble server/i)).toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(HEALTH_RETRY_MS); // second check fails
    });
    expect(screen.getByText(/connecting to the nibble server/i)).toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(HEALTH_RETRY_MS); // third check succeeds
    });
    expect(screen.queryByText(/connecting to the nibble server/i)).not.toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(3);

    // no more polling once the server is up
    await act(async () => {
      await vi.advanceTimersByTimeAsync(HEALTH_RETRY_MS * 5);
    });
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });
});
