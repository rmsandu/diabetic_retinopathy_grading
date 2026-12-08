import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { FundusGradeView } from "@/components/FundusGradeView";
import {
  SAMPLE_CASES,
  buildGradesCsv,
  getAiScoreIfUnblinded,
  hasAiGrade,
  setLoadedAiScores,
  type AiScoreRecord,
  type ClinicianGradeRecord,
} from "@/lib/dr-data";

const CASE = SAMPLE_CASES[0]!;

function savedGrade(imageId: string): ClinicianGradeRecord {
  return {
    imageId,
    doctorId: "DR-001",
    clinicianName: "Dr. Sandu",
    grade: 0,
    lesions: [],
    imageQuality: "good",
    referable: false,
    comment: "",
    gradedAt: "2026-12-08T10:00:00Z",
    modifications: [],
  };
}

// Shapes the backend's /workbench returns (api/data.py score_json).
const REFUSED: AiScoreRecord = {
  imageId: CASE.imageId,
  grade: null,
  confidence: null,
  modelVersion: "swinv2-tiny",
  status: "ungradable",
  qualityTier: "unusable",
  qualityReason: "Image quality insufficient: extremely noisy, unreadable image",
};
const WARNED: AiScoreRecord = {
  imageId: CASE.imageId,
  grade: 0,
  confidence: 0.9,
  modelVersion: "swinv2-tiny",
  status: "graded",
  qualityTier: "poor",
  qualityReason: "Reduced image quality: noisy image; the model tends to grade too low",
};

function renderView(imageId = CASE.imageId) {
  render(
    <FundusGradeView
      cases={[CASE]}
      selectedId={imageId}
      clinicianName="Dr. Sandu"
      doctorId="DR-001"
      gradesByImage={{ [imageId]: savedGrade(imageId) }}
      onSelectId={() => {}}
      onSaveGrade={vi.fn()}
    />,
  );
}

afterEach(() => setLoadedAiScores({}));

describe("AI scores refused by the quality gate", () => {
  it("keeps refused photos from the backend's aiUngradable list, still blinded", () => {
    setLoadedAiScores({}, { [CASE.imageId]: REFUSED });
    expect(getAiScoreIfUnblinded(CASE.imageId, undefined)).toBeNull();
    const ai = getAiScoreIfUnblinded(CASE.imageId, savedGrade(CASE.imageId));
    expect(ai).not.toBeNull();
    expect(hasAiGrade(ai)).toBe(false);
  });

  it("shows 'no AI grade' with the gate's reason and no agreement badge", () => {
    setLoadedAiScores({}, { [CASE.imageId]: REFUSED });
    renderView();
    expect(screen.getByText("Ungradable · no AI grade")).toBeInTheDocument();
    expect(screen.getByRole("note")).toHaveTextContent("extremely noisy");
    expect(screen.queryByTestId("ai-confidence")).not.toBeInTheDocument();
    expect(screen.queryByText(/Agree/)).not.toBeInTheDocument();
  });

  it("shows the quality warning next to a graded AI score", () => {
    setLoadedAiScores({ [CASE.imageId]: WARNED });
    renderView();
    expect(screen.getByTestId("ai-confidence")).toHaveTextContent("90.0%");
    expect(screen.getByRole("link", { name: "swinv2-tiny" })).toHaveAttribute("href", "/model");
    expect(screen.getByRole("note")).toHaveTextContent("tends to grade too low");
  });

  it("exports a refused photo as ai_grade 'ungradable' with no confidence", () => {
    setLoadedAiScores({}, { [CASE.imageId]: REFUSED });
    const csv = buildGradesCsv([CASE], { [CASE.imageId]: savedGrade(CASE.imageId) });
    const row = csv.split("\n")[1]!;
    expect(row).toContain('"ungradable",""');
  });
});
