/** The AI card shows the IDRiD reference grade when the demo sends one (after the visitor's grade). */
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { AiResultCard } from "@/components/AiResultCard";
import type { AiScoreRecord, ClinicianGradeRecord } from "@/lib/dr-data";

const GRADED: ClinicianGradeRecord = {
  imageId: "IDRID-I-0001",
  doctorId: "D-1",
  clinicianName: "Dr A",
  grade: 2,
  lesions: [],
  imageQuality: "good",
  referable: true,
  comment: "",
  gradedAt: "2026-12-31T12:00:00Z",
  modifications: [],
};
const AI: AiScoreRecord = {
  imageId: "IDRID-I-0001",
  grade: 2,
  confidence: 0.7,
  modelVersion: "m@1",
};

describe("AiResultCard reference grade", () => {
  it("shows the reference grade and macular oedema risk", () => {
    render(
      <AiResultCard
        existing={GRADED}
        revealedAi={AI}
        reference={{ imageId: "IDRID-I-0001", drGrade: 3, dmeRisk: 2 }}
      />,
    );
    const row = screen.getByTestId("reference-grade");
    expect(row).toHaveTextContent(/IDRiD reference grade/);
    expect(row).toHaveTextContent(/Severe NPDR/);
    expect(row).toHaveTextContent(/oedema risk: high/);
  });

  it("has no reference row on the workbench (no reference sent)", () => {
    render(<AiResultCard existing={GRADED} revealedAi={AI} />);
    expect(screen.queryByTestId("reference-grade")).not.toBeInTheDocument();
  });
});
