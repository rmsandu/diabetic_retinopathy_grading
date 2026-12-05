import { describe, expect, it } from "vitest";
import {
  computeAgreementSummary,
  getAiScoreIfUnblinded,
  isReferable,
  type ClinicianGradeRecord,
} from "../lib/dr-data";

describe("DR grading rules and agreement metrics", () => {
  it("marks grade 2 and above as referable DR", () => {
    expect(isReferable(0)).toBe(false);
    expect(isReferable(1)).toBe(false);
    expect(isReferable(2)).toBe(true);
    expect(isReferable(3)).toBe(true);
    expect(isReferable(4)).toBe(true);
  });

  it("keeps AI score strictly blinded until clinician submits a grade", () => {
    expect(getAiScoreIfUnblinded("1002_left", undefined)).toBeNull();
    const saved: ClinicianGradeRecord = {
      imageId: "1002_left",
      clinicianName: "Dr. Sandu",
      grade: 2,
      lesions: ["Haemorrhages"],
      imageQuality: "good",
      referable: true,
      comment: "",
      gradedAt: "2026-12-05T19:30:00Z",
    };
    const revealed = getAiScoreIfUnblinded("1002_left", saved);
    expect(revealed).not.toBeNull();
    expect(revealed?.grade).toBe(2);
  });

  it("computes exact agreement, within-1 agreement, QWK, and referable counts", () => {
    const summary = computeAgreementSummary([
      { clinician: 0, ai: 0 },
      { clinician: 1, ai: 2 },
      { clinician: 2, ai: 2 },
      { clinician: 3, ai: 2 },
      { clinician: 4, ai: 4 },
    ]);
    expect(summary.nPaired).toBe(5);
    expect(summary.exactAgreement).toBeCloseTo(3 / 5);
    expect(summary.withinOneAgreement).toBeCloseTo(1.0);
    expect(summary.qwk).toBeGreaterThan(0.8);
    expect(summary.tp).toBe(3);
    expect(summary.tn).toBe(1);
    expect(summary.fp).toBe(1);
    expect(summary.fn).toBe(0);
  });
});