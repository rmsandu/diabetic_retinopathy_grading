import { apiFetch } from "@/lib/api-client";
import type {
  AiScoreRecord,
  ClinicianGradeRecord,
  DRGrade,
  FundusCase,
  ReferenceGrade,
} from "@/lib/dr-data";

export interface WorkbenchData {
  userId: string;
  isAdmin: boolean;
  /** Sign-in email of this account. */
  email: string;
  fullName: string;
  doctorId: string;
  /** Name and doctor ID are saved on the server; grading is allowed only then. */
  profileComplete: boolean;
  cases: FundusCase[];
  grades: Record<string, ClinicianGradeRecord>;
  aiScores: Record<string, AiScoreRecord>;
  /** Photos the backend's quality gate refused: an AI score with no grade, and the reason. */
  aiUngradable?: Record<string, AiScoreRecord>;
  /** Public demo only: the IDRiD reference grade of each photo this visitor has graded. */
  referenceGrades?: Record<string, ReferenceGrade>;
}

/** One call: cases (with signed image URLs), own grades + history, and the AI scores this user may see.
 *  Blinding (AI score only after your own grade) is enforced by the backend, not here. */
export async function fetchWorkbench(): Promise<WorkbenchData> {
  return apiFetch<WorkbenchData>("/workbench");
}

export async function saveGradeRecord(
  _userId: string,
  record: ClinicianGradeRecord,
): Promise<void> {
  const { modifications: _mods, imageId, ...body } = record;
  await apiFetch(`/grades/${encodeURIComponent(imageId)}`, {
    method: "PUT",
    body: JSON.stringify(body),
  });
}

export async function saveProfile(
  _userId: string,
  fullName: string,
  doctorId: string,
): Promise<void> {
  await apiFetch("/me/profile", { method: "PUT", body: JSON.stringify({ fullName, doctorId }) });
}

export interface TruthRow {
  imageId: string;
  drGrade: DRGrade;
  dmeRisk: number | null;
}

export async function fetchGroundTruth(): Promise<TruthRow[]> {
  return apiFetch<TruthRow[]>("/ground-truth");
}

/** Admin: upserts labels for images that exist; returns how many were saved / skipped. */
export async function saveGroundTruth(
  rows: TruthRow[],
): Promise<{ saved: number; skipped: number }> {
  return apiFetch("/ground-truth", { method: "PUT", body: JSON.stringify(rows) });
}

/** Admin: uploads image files into the backend's image store and creates their cases. */
export async function uploadCaseImages(
  files: File[],
  split: string,
): Promise<{ saved: number; failed: string[] }> {
  const form = new FormData();
  for (const f of files) form.append("files", f, f.name);
  form.append("split", split);
  return apiFetch("/admin/images", { method: "POST", body: form });
}

export interface ScoreBatchResult {
  scored: number;
  remaining: number;
  failed: string[];
}

/** Any signed-in user: scores up to batchSize unscored images with the model inside the backend. */
export async function scoreUnscoredCases(batchSize = 5): Promise<ScoreBatchResult> {
  return apiFetch("/score", { method: "POST", body: JSON.stringify({ batchSize }) });
}

/** Parses the IDRiD disease-grading CSV ("Image name, Retinopathy grade, Risk of macular edema"). */
export function parseIdridLabels(csv: string): TruthRow[] {
  const lines = csv.split(/\r?\n/).filter((l) => l.trim().length > 0);
  const header = (lines[0] ?? "").split(",").map((h) => h.trim().toLowerCase());
  const nameIdx = header.findIndex((h) => h.includes("image"));
  const gradeIdx = header.findIndex((h) => h.includes("retinopathy"));
  const dmeIdx = header.findIndex((h) => h.includes("edema") || h.includes("oedema"));
  if (nameIdx < 0 || gradeIdx < 0)
    throw new Error("CSV needs 'Image name' and 'Retinopathy grade' columns.");
  const rows: TruthRow[] = [];
  for (const line of lines.slice(1)) {
    const cells = line.split(",").map((c) => c.trim());
    const name = cells[nameIdx];
    const grade = Number(cells[gradeIdx]);
    if (!name || !Number.isInteger(grade) || grade < 0 || grade > 4) continue;
    const dmeRaw = dmeIdx >= 0 ? Number(cells[dmeIdx]) : Number.NaN;
    rows.push({
      imageId: name.replace(/\.(jpe?g|png|tiff?)$/i, ""),
      drGrade: grade as DRGrade,
      dmeRisk: Number.isInteger(dmeRaw) ? dmeRaw : null,
    });
  }
  return rows;
}
