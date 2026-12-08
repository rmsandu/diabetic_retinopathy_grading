import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ScoreCard } from "@/components/ScoreCard";
import { scoreUnscoredCases } from "@/lib/workbench-data";

vi.mock("@/lib/workbench-data", () => ({ scoreUnscoredCases: vi.fn() }));
const score = vi.mocked(scoreUnscoredCases);

afterEach(() => vi.clearAllMocks());

describe("ScoreCard (any signed-in user)", () => {
  it("scores in batches until nothing is left, then reloads the workbench", async () => {
    score
      .mockResolvedValueOnce({ scored: 5, remaining: 2, failed: [] })
      .mockResolvedValueOnce({ scored: 2, remaining: 0, failed: [] });
    const onChanged = vi.fn();
    render(<ScoreCard onChanged={onChanged} />);
    fireEvent.click(screen.getByRole("button", { name: "Score new photos" }));
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Scored 7 · 0 left"));
    expect(score).toHaveBeenCalledTimes(2);
    expect(onChanged).toHaveBeenCalledTimes(1);
  });

  it("says so when every photo already has a score", async () => {
    score.mockResolvedValueOnce({ scored: 0, remaining: 0, failed: [] });
    const onChanged = vi.fn();
    render(<ScoreCard onChanged={onChanged} />);
    fireEvent.click(screen.getByRole("button", { name: "Score new photos" }));
    await waitFor(() =>
      expect(screen.getByRole("status")).toHaveTextContent("All photos already have an AI score."),
    );
    expect(onChanged).not.toHaveBeenCalled();
  });

  it("stops and reports photos that could not be scored", async () => {
    score.mockResolvedValueOnce({ scored: 0, remaining: 1, failed: ["BROKEN_01"] });
    render(<ScoreCard onChanged={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Score new photos" }));
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("failed: BROKEN_01"));
    expect(score).toHaveBeenCalledTimes(1);
  });

  it("shows a backend error", async () => {
    score.mockRejectedValueOnce(new Error("Sign-in required"));
    render(<ScoreCard onChanged={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Score new photos" }));
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Sign-in required"));
  });
});
