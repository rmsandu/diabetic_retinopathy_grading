import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ClinicianProfileCard } from "@/components/ClinicianProfileCard";
import { HelpTip } from "@/components/HelpTip";
import { ConfidenceHelp } from "@/components/AiResultCard";
import { MetricsCiChart } from "@/components/charts/MetricsCiChart";
import { CITATIONS } from "@/lib/citations";
import { MODEL_CARD } from "@/lib/model-card";

describe("step 1: clinician details", () => {
  it("keeps Save disabled until name and doctor ID are both filled, then saves them", async () => {
    const onSave = vi.fn().mockResolvedValue(undefined);
    render(
      <ClinicianProfileCard
        savedName=""
        savedDoctorId=""
        saved={false}
        email="doc@example.org"
        onSave={onSave}
      />,
    );
    const save = screen.getByRole("button", { name: "Save details" });
    expect(save).toBeDisabled();
    expect(screen.getByText("doc@example.org")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Clinician name"), { target: { value: " Dr. Sandu " } });
    expect(save).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Doctor ID"), { target: { value: "DR-001" } });
    expect(save).toBeEnabled();

    await act(async () => {
      fireEvent.click(save);
    });
    expect(onSave).toHaveBeenCalledWith("Dr. Sandu", "DR-001");
  });

  it("shows saved details, and editing them locks grading until saved or cancelled", async () => {
    const onEditingChange = vi.fn();
    render(
      <ClinicianProfileCard
        savedName="Dr. Sandu"
        savedDoctorId="DR-001"
        saved
        email="doc@example.org"
        onSave={vi.fn()}
        onEditingChange={onEditingChange}
      />,
    );
    expect(screen.getByTestId("profile-summary")).toHaveTextContent("DR-001");
    expect(onEditingChange).toHaveBeenLastCalledWith(false);

    fireEvent.click(screen.getByRole("button", { name: /Edit details/ }));
    expect(onEditingChange).toHaveBeenLastCalledWith(true);
    expect(screen.getByRole("button", { name: "Save details" })).toBeDisabled(); // nothing changed yet

    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(onEditingChange).toHaveBeenLastCalledWith(false));
  });
});

describe("'?' help next to the AI result", () => {
  it("opens on hover, stays open on click, and closes with Escape", () => {
    render(
      <HelpTip label="How is confidence computed?">
        <ConfidenceHelp />
      </HelpTip>,
    );
    const button = screen.getByRole("button", { name: "How is confidence computed?" });
    expect(screen.queryByText(/How confidence is computed/)).not.toBeInTheDocument();

    fireEvent.mouseEnter(button.parentElement!);
    expect(screen.getByText(/How confidence is computed/)).toBeInTheDocument();
    fireEvent.mouseLeave(button.parentElement!);
    expect(screen.queryByText(/How confidence is computed/)).not.toBeInTheDocument();

    fireEvent.click(button);
    expect(button).toHaveAttribute("aria-expanded", "true");
    fireEvent.mouseLeave(button.parentElement!);
    expect(screen.getByText(/How confidence is computed/)).toBeInTheDocument(); // pinned

    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByText(/How confidence is computed/)).not.toBeInTheDocument();
  });

  it("explains confidence with the temperature and thresholds the server uses", () => {
    render(<ConfidenceHelp />);
    const text = document.body.textContent ?? "";
    expect(text).toContain(`T = ${MODEL_CARD.calibration.temperature.toFixed(3)}`);
    expect(text).toContain("65%");
    expect(text).toContain("15%");
  });
});

describe("model page data and charts", () => {
  it("shows every metric with its 95% CI, also as a table", () => {
    const { eam_test: eam, idrid_external: idrid } = MODEL_CARD.cohorts;
    render(<MetricsCiChart metrics={["qwk", "referable_dr_auroc"]} eam={eam} idrid={idrid} />);
    expect(
      screen.getByRole("img", { name: /Quadratic weighted kappa, IDRiD: 0\.815/ }),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Table" }));
    const q = idrid.metrics.qwk;
    expect(screen.getByText(`${q.low!.toFixed(3)} – ${q.high!.toFixed(3)}`)).toBeInTheDocument();
  });

  it("describes the served run and the external test set", () => {
    expect(MODEL_CARD.run).toBe("clean_v1_A_ce_512");
    expect(MODEL_CARD.training.imageSize).toBe(512);
    expect(MODEL_CARD.cohorts.idrid_external.n).toBe(516);
    expect(MODEL_CARD.servedIdrid?.modelVersion).toMatch(/^clean_v1_A_ce_512@[0-9a-f]{12}$/);
  });

  it("cites IDRiD and Swin Transformer V2 with links", () => {
    const ids = CITATIONS.map((c) => c.id);
    expect(ids).toEqual(expect.arrayContaining(["idrid", "swinv2", "eam", "icdr"]));
    for (const c of CITATIONS)
      expect(c.links.every((l) => l.href.startsWith("https://"))).toBe(true);
    expect(CITATIONS.find((c) => c.id === "swinv2")!.text).toContain("Swin Transformer V2");
  });
});

describe("step numbers", () => {
  it("keeps the number of a done step and adds a small check", () => {
    render(
      <ClinicianProfileCard
        compact
        savedName="Dr. Sandu"
        savedDoctorId="DR-001"
        saved
        email="doc@example.org"
        onSave={vi.fn()}
      />,
    );
    const heading = screen.getByRole("heading", { name: /Step 1: Your details \(done\)/ });
    const badge = heading.closest("div")!.parentElement!.querySelector("[data-state='done']")!;
    expect(badge).toHaveTextContent("1");
    expect(badge.querySelector("svg")).not.toBeNull();
  });
});
