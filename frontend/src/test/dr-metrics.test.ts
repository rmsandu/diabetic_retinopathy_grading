import { describe, expect, it } from "vitest";
import {
  SAMPLE_CASES,
  buildGradesCsv,
  computeAgreementSummary,
  getAiScoreIfUnblinded,
  isReferable,
  normalizeStoredGrades,
  recordGradeModification,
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
      doctorId: "DR-001",
      clinicianName: "Dr. Sandu",
      grade: 2,
      lesions: ["Haemorrhages"],
      imageQuality: "good",
      referable: true,
      comment: "",
      gradedAt: "2026-12-05T19:30:00Z",
      modifications: [
        {
          timestamp: "2026-12-05T19:30:00Z",
          doctorId: "DR-001",
          clinicianName: "Dr. Sandu",
          grade: 2,
          lesions: ["Haemorrhages"],
          imageQuality: "good",
          referable: true,
          comment: "",
        },
      ],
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

  it("records a timestamp and doctor ID for each saved modification", () => {
    const first = recordGradeModification(undefined, {
      imageId: "1001_left",
      doctorId: "DR-104",
      clinicianName: "Dr. Sandu",
      grade: 1,
      lesions: ["Microaneurysms"],
      imageQuality: "good",
      referable: false,
      comment: "Initial review",
      timestamp: "2026-12-05T22:00:00.000Z",
    });

    expect(first.doctorId).toBe("DR-104");
    expect(first.gradedAt).toBe("2026-12-05T22:00:00.000Z");
    expect(first.modifications).toHaveLength(1);

    const second = recordGradeModification(first, {
      imageId: "1001_left",
      doctorId: "DR-208",
      clinicianName: "Dr. Patel",
      grade: 2,
      lesions: ["Microaneurysms", "Haemorrhages"],
      imageQuality: "adequate",
      referable: true,
      comment: "Second opinion upgrade",
      timestamp: "2026-12-05T22:15:00.000Z",
    });

    expect(second.doctorId).toBe("DR-208");
    expect(second.gradedAt).toBe("2026-12-05T22:15:00.000Z");
    expect(second.modifications).toHaveLength(2);
    expect(second.modifications[0]?.doctorId).toBe("DR-104");
    expect(second.modifications[0]?.timestamp).toBe("2026-12-05T22:00:00.000Z");
    expect(second.modifications[1]?.doctorId).toBe("DR-208");
    expect(second.modifications[1]?.timestamp).toBe("2026-12-05T22:15:00.000Z");
  });

  it("saves an ungradable assessment without lesions, referral, or a clinical comment", () => {
    const saved = recordGradeModification(undefined, {
      imageId: "1001_left",
      doctorId: "DR-001",
      clinicianName: "Dr. Sandu",
      grade: 4,
      lesions: ["Neovascularisation"],
      imageQuality: "ungradable",
      referable: true,
      comment: "This should not be saved as a grading comment",
      timestamp: "2026-12-07T16:50:00.000Z",
    });

    expect(saved.imageQuality).toBe("ungradable");
    expect(saved.lesions).toEqual([]);
    expect(saved.referable).toBe(false);
    expect(saved.comment).toBe("");
    expect(saved.modifications[0]?.lesions).toEqual([]);
    expect(saved.modifications[0]?.referable).toBe(false);

    const csv = buildGradesCsv(SAMPLE_CASES, { "1001_left": saved });
    expect(csv.split("\n")[1]).toContain('"54","","","ungradable"');
  });

  it("rejects saving a modification without a doctor ID", () => {
    expect(() =>
      recordGradeModification(undefined, {
        imageId: "1001_left",
        doctorId: "   ",
        clinicianName: "Dr. Sandu",
        grade: 0,
        lesions: [],
        imageQuality: "good",
        referable: false,
        comment: "",
      }),
    ).toThrow("Doctor ID is required");
  });

  it("preserves legacy stored grades and includes doctor ID and modification count in CSV", () => {
    const normalized = normalizeStoredGrades({
      "1001_left": {
        imageId: "1001_left",
        clinicianName: "Dr. Sandu",
        grade: 1,
        lesions: ["Microaneurysms"],
        imageQuality: "good",
        referable: false,
        comment: "Legacy entry",
        gradedAt: "2026-12-05T20:00:00.000Z",
      },
    });

    const legacy = normalized["1001_left"];
    expect(legacy?.doctorId).toBe("LEGACY");
    expect(legacy?.modifications).toHaveLength(1);

    const updated = recordGradeModification(legacy, {
      imageId: "1001_left",
      doctorId: "DR-001",
      clinicianName: "Dr. Sandu",
      grade: 2,
      lesions: ["Microaneurysms", "Hard exudates"],
      imageQuality: "good",
      referable: true,
      comment: "Updated",
      timestamp: "2026-12-05T22:30:00.000Z",
    });

    const csv = buildGradesCsv(SAMPLE_CASES, { "1001_left": updated });
    const lines = csv.split("\n");
    expect(lines[0]).toContain("doctor_id");
    expect(lines[0]).toContain("modification_count");
    expect(lines[1]).toContain('"DR-001"');
    expect(lines[1]).toContain('"2"');
  });
});
