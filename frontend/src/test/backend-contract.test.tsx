/**
 * Contract with the backend: fixtures/workbench.json is a real /api/workbench response (a clinician
 * who graded one photo twice and one photo the quality gate refused), written by
 * tests/test_data_api.py::test_workbench_response_matches_the_frontend_fixture, which fails when
 * the backend's response changes shape. This file fails when the UI's types or logic no longer
 * fit that response. Regenerate the fixture from the repo root with
 *   UPDATE_CONTRACT_FIXTURE=1 pytest tests/test_data_api.py -k fixture
 */
import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { FundusGradeView } from "@/components/FundusGradeView";
import {
  buildGradesCsv,
  getAiScoreIfUnblinded,
  hasAiGrade,
  setLoadedAiScores,
  type AiScoreRecord,
  type ClinicianGradeRecord,
  type FundusCase,
  type GradeModification,
} from "@/lib/dr-data";
import type { WorkbenchData } from "@/lib/workbench-data";
import fixture from "./fixtures/workbench.json";

const data = fixture as unknown as WorkbenchData;

/** Keys a type requires (not optional). Listing them as Record<RequiredKeys<T>, true> makes tsc fail
 *  when the UI type gains or renames a required field that this test (and the fixture) lacks. */
type RequiredKeys<T> = { [K in keyof T]-?: object extends Pick<T, K> ? never : K }[keyof T];

const CASE_KEYS: Record<RequiredKeys<FundusCase>, true> = {
  imageId: true,
  patientId: true,
  eye: true,
  age: true,
  imageUrl: true,
};
const GRADE_KEYS: Record<RequiredKeys<ClinicianGradeRecord>, true> = {
  imageId: true,
  doctorId: true,
  clinicianName: true,
  grade: true,
  lesions: true,
  imageQuality: true,
  referable: true,
  comment: true,
  gradedAt: true,
  modifications: true,
};
const MOD_KEYS: Record<RequiredKeys<GradeModification>, true> = {
  timestamp: true,
  doctorId: true,
  clinicianName: true,
  grade: true,
  lesions: true,
  imageQuality: true,
  referable: true,
  comment: true,
};
const SCORE_KEYS: Record<RequiredKeys<AiScoreRecord>, true> = {
  imageId: true,
  grade: true,
  confidence: true,
  modelVersion: true,
};
const WORKBENCH_KEYS: Record<RequiredKeys<WorkbenchData>, true> = {
  userId: true,
  isAdmin: true,
  email: true,
  fullName: true,
  doctorId: true,
  profileComplete: true,
  cases: true,
  grades: true,
  aiScores: true,
};

function expectKeys(obj: object, keys: object, what: string) {
  for (const k of Object.keys(keys)) expect(obj, `${what} lacks "${k}"`).toHaveProperty(k);
}

const GRADES = [0, 1, 2, 3, 4];

afterEach(() => setLoadedAiScores({}));

describe("backend /api/workbench response (fixture)", () => {
  it("has every field the UI types require", () => {
    expectKeys(data, WORKBENCH_KEYS, "workbench");
    expect(data.cases.length).toBeGreaterThan(0);
    for (const c of data.cases) {
      expectKeys(c, CASE_KEYS, `case ${c.imageId}`);
      expect(["left", "right", "unknown"]).toContain(c.eye);
      expect(c.imageUrl).toMatch(/^\/api\/images\/.+\?exp=\d+&sig=/);
    }
    for (const g of Object.values(data.grades)) {
      expectKeys(g, GRADE_KEYS, `grade ${g.imageId}`);
      expect(GRADES).toContain(g.grade);
      expect(["good", "adequate", "ungradable"]).toContain(g.imageQuality);
      expect(g.modifications.length).toBeGreaterThan(0);
      for (const m of g.modifications) expectKeys(m, MOD_KEYS, `modification of ${g.imageId}`);
    }
    for (const s of [...Object.values(data.aiScores), ...Object.values(data.aiUngradable ?? {})]) {
      expectKeys(s, SCORE_KEYS, `AI score ${s.imageId}`);
    }
  });

  it("puts graded AI scores in aiScores and refused photos in aiUngradable", () => {
    for (const s of Object.values(data.aiScores)) {
      expect(hasAiGrade(s)).toBe(true);
      expect(GRADES).toContain(s.grade);
    }
    const refused = Object.values(data.aiUngradable ?? {});
    expect(refused.length).toBeGreaterThan(0);
    for (const s of refused) {
      expect(hasAiGrade(s)).toBe(false);
      expect(s.status).toBe("ungradable");
      expect(s.qualityReason).toBeTruthy();
    }
  });

  it("unblinds the scores once loaded, and keeps the grade history in order", () => {
    setLoadedAiScores(data.aiScores, data.aiUngradable);
    for (const [imageId, grade] of Object.entries(data.grades)) {
      expect(getAiScoreIfUnblinded(imageId, grade)).not.toBeNull();
      expect(grade.modifications.at(-1)?.grade).toBe(
        grade.imageQuality === "ungradable" ? 0 : grade.grade,
      );
    }
  });

  it("renders a refused photo from the response as 'no AI grade' with the reason", () => {
    setLoadedAiScores(data.aiScores, data.aiUngradable);
    const refused = Object.values(data.aiUngradable ?? {})[0]!;
    const c = data.cases.find((x) => x.imageId === refused.imageId)!;
    render(
      <FundusGradeView
        cases={[c]}
        selectedId={c.imageId}
        clinicianName={data.fullName}
        doctorId={data.doctorId}
        gradesByImage={data.grades}
        onSelectId={() => {}}
        onSaveGrade={vi.fn()}
      />,
    );
    expect(screen.getByText("Ungradable · no AI grade")).toBeInTheDocument();
  });

  it("exports the response as CSV, one row per graded photo", () => {
    setLoadedAiScores(data.aiScores, data.aiUngradable);
    const lines = buildGradesCsv(data.cases, data.grades).trim().split("\n");
    expect(lines).toHaveLength(1 + Object.keys(data.grades).length);
  });

  it("carries the audit metadata: sign-in email and model version on every grade and edit", () => {
    expect(data.profileComplete).toBe(true);
    for (const g of Object.values(data.grades)) {
      expect(g.userEmail).toBe(data.email);
      expect(g.modelVersion).toBeTruthy();
      for (const m of g.modifications) {
        expect(m.userEmail).toBe(data.email);
        expect(m.modelVersion).toBeTruthy();
      }
    }
    setLoadedAiScores(data.aiScores, data.aiUngradable);
    const [header, row] = buildGradesCsv(data.cases, data.grades).split("\n");
    expect(header).toContain("user_email");
    expect(header).toContain("model_version");
    expect(row).toContain(data.email);
  });
});
