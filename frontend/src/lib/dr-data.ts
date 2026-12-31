export type DRGrade = 0 | 1 | 2 | 3 | 4;
export type EyeSide = "left" | "right" | "unknown";
export type ImageQuality = "good" | "adequate" | "ungradable";

export interface FundusCase {
  imageId: string;
  patientId: string;
  eye: EyeSide;
  age: number | null;
  imageUrl: string;
  split?: string;
}

export interface GradeModification {
  timestamp: string;
  doctorId: string;
  clinicianName: string;
  grade: DRGrade;
  lesions: string[];
  imageQuality: ImageQuality;
  referable: boolean;
  comment: string;
  /** Sign-in email of the account that saved this entry (set by the backend). */
  userEmail?: string | null;
  /** Model version of the AI score this grade is compared with (set by the backend). */
  modelVersion?: string | null;
}

export interface ClinicianGradeRecord {
  imageId: string;
  doctorId: string;
  clinicianName: string;
  grade: DRGrade;
  lesions: string[];
  imageQuality: ImageQuality;
  referable: boolean;
  comment: string;
  gradedAt: string;
  modifications: GradeModification[];
  userEmail?: string | null;
  modelVersion?: string | null;
}

/** The model's score for one image. `grade` and `confidence` are null when the backend's quality
 *  gate refused the photo (black or extremely noisy frame): the model was not run on it. */
export interface AiScoreRecord {
  imageId: string;
  grade: DRGrade | null;
  confidence: number | null;
  modelVersion: string;
  /** "graded", or "ungradable" when the quality gate refused the photo. */
  status?: string;
  /** "ok", "poor" (graded, with a warning) or "unusable" (refused, no grade). */
  qualityTier?: string | null;
  /** Why the photo was refused, or what lowers its quality; null for a clean photo. */
  qualityReason?: string | null;
  pReferable?: number | null;
  uncertain?: boolean | null;
}

/** An AI score that carries a DR grade (the quality gate let the photo through). */
export type GradedAiScore = AiScoreRecord & { grade: DRGrade; confidence: number };

export function hasAiGrade(score: AiScoreRecord | null | undefined): score is GradedAiScore {
  return score != null && score.grade !== null && score.confidence !== null;
}

export const DR_GRADES: readonly DRGrade[] = [0, 1, 2, 3, 4];

export const DR_LABELS: Record<DRGrade, string> = {
  0: "No DR",
  1: "Mild NPDR",
  2: "Moderate NPDR",
  3: "Severe NPDR",
  4: "Proliferative DR",
};

export const DR_SHORT_LABELS: Record<DRGrade, string> = {
  0: "0 · No DR",
  1: "1 · Mild",
  2: "2 · Moderate",
  3: "3 · Severe",
  4: "4 · PDR",
};

export const LESION_OPTIONS: readonly string[] = [
  "Microaneurysms",
  "Haemorrhages",
  "Hard exudates",
  "Cotton wool spots",
  "Venous beading",
  "IRMA",
  "Neovascularisation",
];

export const SAMPLE_CASES: readonly FundusCase[] = [
  {
    imageId: "1001_left",
    patientId: "1001",
    eye: "left",
    age: 54,
    imageUrl: "/sample-fundus/1001_left.png",
  },
  {
    imageId: "1001_right",
    patientId: "1001",
    eye: "right",
    age: 54,
    imageUrl: "/sample-fundus/1001_right.png",
  },
  {
    imageId: "1002_left",
    patientId: "1002",
    eye: "left",
    age: 67,
    imageUrl: "/sample-fundus/1002_left.png",
  },
  {
    imageId: "1002_right",
    patientId: "1002",
    eye: "right",
    age: 67,
    imageUrl: "/sample-fundus/1002_right.png",
  },
  {
    imageId: "1003_left",
    patientId: "1003",
    eye: "left",
    age: 49,
    imageUrl: "/sample-fundus/1003_left.png",
  },
  {
    imageId: "1003_right",
    patientId: "1003",
    eye: "right",
    age: 49,
    imageUrl: "/sample-fundus/1003_right.png",
  },
];

// Blinded AI scores kept separate and only returned via getAiScoreIfUnblinded().
// The live app replaces these with scores the database releases (row-level security
// only returns a score once this clinician has saved a grade for that image).
let BLINDED_AI_SCORES: Record<string, AiScoreRecord> = {
  "1001_left": { imageId: "1001_left", grade: 0, confidence: 0.91, modelVersion: "custom-dr-v1" },
  "1001_right": { imageId: "1001_right", grade: 1, confidence: 0.84, modelVersion: "custom-dr-v1" },
  "1002_left": { imageId: "1002_left", grade: 2, confidence: 0.88, modelVersion: "custom-dr-v1" },
  "1002_right": { imageId: "1002_right", grade: 3, confidence: 0.82, modelVersion: "custom-dr-v1" },
  "1003_left": { imageId: "1003_left", grade: 1, confidence: 0.79, modelVersion: "custom-dr-v1" },
  "1003_right": { imageId: "1003_right", grade: 4, confidence: 0.93, modelVersion: "custom-dr-v1" },
};

/** Loads the scores the backend released. `ungradable` holds the photos the quality gate refused
 *  (sent apart by the backend, with no grade); they are kept so the UI can say why there is no AI grade. */
export function setLoadedAiScores(
  scores: Record<string, AiScoreRecord>,
  ungradable: Record<string, AiScoreRecord> = {},
): void {
  BLINDED_AI_SCORES = { ...ungradable, ...scores };
}

/** The dataset's reference grade for a photo (IDRiD experts' label). Only the public demo sends
 *  these, and only for photos the visitor has graded; the clinical workbench keeps them admin-only. */
export interface ReferenceGrade {
  imageId: string;
  drGrade: DRGrade;
  dmeRisk: number | null;
}

let REFERENCE_GRADES: Record<string, ReferenceGrade> = {};

export function setLoadedReferenceGrades(grades: Record<string, ReferenceGrade> = {}): void {
  REFERENCE_GRADES = grades;
}

/** Like the AI score: nothing before the clinician saved their own grade for the photo. */
export function getReferenceIfUnblinded(
  imageId: string,
  clinicianGrade: ClinicianGradeRecord | undefined,
): ReferenceGrade | null {
  if (!clinicianGrade) return null;
  return REFERENCE_GRADES[imageId] ?? null;
}

export function isReferable(grade: DRGrade): boolean {
  return grade >= 2;
}

export interface GradeSubmissionInput {
  imageId: string;
  doctorId: string;
  clinicianName: string;
  grade: DRGrade;
  lesions: string[];
  imageQuality: ImageQuality;
  referable: boolean;
  comment: string;
  timestamp?: string;
}

export function recordGradeModification(
  existing: ClinicianGradeRecord | undefined,
  input: GradeSubmissionInput,
): ClinicianGradeRecord {
  const doctorId = input.doctorId.trim();
  if (!doctorId) {
    throw new Error("Doctor ID is required to save a grade modification.");
  }

  const clinicianName = input.clinicianName.trim() || "Clinician";
  const timestamp = input.timestamp ?? new Date().toISOString();
  const ungradable = input.imageQuality === "ungradable";
  const grade = ungradable ? 0 : input.grade;
  const comment = ungradable ? "" : input.comment.trim();
  const lesions = ungradable ? [] : [...input.lesions];
  const referable = ungradable ? false : input.referable;

  const entry: GradeModification = {
    timestamp,
    doctorId,
    clinicianName,
    grade,
    lesions,
    imageQuality: input.imageQuality,
    referable,
    comment,
  };

  const priorHistory: GradeModification[] = existing
    ? existing.modifications && existing.modifications.length > 0
      ? existing.modifications
      : [
          {
            timestamp: existing.gradedAt,
            doctorId: existing.doctorId || "LEGACY",
            clinicianName: existing.clinicianName,
            grade: existing.grade,
            lesions: [...existing.lesions],
            imageQuality: existing.imageQuality,
            referable: existing.referable,
            comment: existing.comment,
          },
        ]
    : [];

  return {
    imageId: input.imageId,
    doctorId,
    clinicianName,
    grade,
    lesions,
    imageQuality: input.imageQuality,
    referable,
    comment,
    gradedAt: timestamp,
    modifications: [...priorHistory, entry],
  };
}

export function normalizeStoredGrades(raw: unknown): Record<string, ClinicianGradeRecord> {
  if (!raw || typeof raw !== "object") return {};
  const normalized: Record<string, ClinicianGradeRecord> = {};
  for (const [imageId, value] of Object.entries(raw as Record<string, unknown>)) {
    if (!value || typeof value !== "object") continue;
    const rec = value as Partial<ClinicianGradeRecord>;
    if (typeof rec.grade !== "number") continue;
    const doctorId =
      typeof rec.doctorId === "string" && rec.doctorId.trim() ? rec.doctorId.trim() : "LEGACY";
    const clinicianName =
      typeof rec.clinicianName === "string" && rec.clinicianName.trim()
        ? rec.clinicianName
        : "Clinician";
    const lesions = Array.isArray(rec.lesions)
      ? rec.lesions.filter((x): x is string => typeof x === "string")
      : [];
    const imageQuality: ImageQuality =
      rec.imageQuality === "adequate" || rec.imageQuality === "ungradable"
        ? rec.imageQuality
        : "good";
    const referable =
      typeof rec.referable === "boolean" ? rec.referable : isReferable(rec.grade as DRGrade);
    const comment = typeof rec.comment === "string" ? rec.comment : "";
    const gradedAt = typeof rec.gradedAt === "string" ? rec.gradedAt : new Date().toISOString();
    const modifications =
      Array.isArray(rec.modifications) && rec.modifications.length > 0
        ? rec.modifications
        : [
            {
              timestamp: gradedAt,
              doctorId,
              clinicianName,
              grade: rec.grade as DRGrade,
              lesions,
              imageQuality,
              referable,
              comment,
            },
          ];

    normalized[imageId] = {
      imageId,
      doctorId,
      clinicianName,
      grade: rec.grade as DRGrade,
      lesions,
      imageQuality,
      referable,
      comment,
      gradedAt,
      modifications,
    };
  }
  return normalized;
}

export function formatAuditTimestamp(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return iso;
  return `${parsed.toISOString().replace("T", " ").slice(0, 19)} UTC`;
}

export function getAiScoreIfUnblinded(
  imageId: string,
  clinicianGrade: ClinicianGradeRecord | undefined,
): AiScoreRecord | null {
  if (!clinicianGrade) return null;
  return BLINDED_AI_SCORES[imageId] ?? null;
}

export interface AgreementSummary {
  nPaired: number;
  exactAgreement: number | null;
  withinOneAgreement: number | null;
  qwk: number | null;
  referableAgreement: number | null;
  referableSensitivity: number | null;
  referableSpecificity: number | null;
  tp: number;
  tn: number;
  fp: number;
  fn: number;
  confusionMatrix: number[][];
}

export function computeAgreementSummary(
  pairs: ReadonlyArray<{ clinician: DRGrade; ai: DRGrade }>,
): AgreementSummary {
  const cm: number[][] = Array.from({ length: 5 }, () => [0, 0, 0, 0, 0]);
  const n = pairs.length;
  if (n === 0) {
    return {
      nPaired: 0,
      exactAgreement: null,
      withinOneAgreement: null,
      qwk: null,
      referableAgreement: null,
      referableSensitivity: null,
      referableSpecificity: null,
      tp: 0,
      tn: 0,
      fp: 0,
      fn: 0,
      confusionMatrix: cm,
    };
  }

  let exact = 0;
  let withinOne = 0;
  let tp = 0;
  let tn = 0;
  let fp = 0;
  let fn = 0;
  const rowSum = [0, 0, 0, 0, 0];
  const colSum = [0, 0, 0, 0, 0];

  for (const { clinician, ai } of pairs) {
    const row = cm[clinician];
    if (row) {
      row[ai] = (row[ai] ?? 0) + 1;
    }
    rowSum[clinician] = (rowSum[clinician] ?? 0) + 1;
    colSum[ai] = (colSum[ai] ?? 0) + 1;
    if (clinician === ai) exact += 1;
    if (Math.abs(clinician - ai) <= 1) withinOne += 1;
    const cRef = isReferable(clinician);
    const aRef = isReferable(ai);
    if (cRef && aRef) tp += 1;
    else if (!cRef && !aRef) tn += 1;
    else if (!cRef && aRef) fp += 1;
    else fn += 1;
  }

  let observedWeighted = 0;
  let expectedWeighted = 0;
  for (let i = 0; i < 5; i += 1) {
    for (let j = 0; j < 5; j += 1) {
      const w = ((i - j) * (i - j)) / 16;
      const obs = (cm[i]?.[j] ?? 0) / n;
      const exp = ((rowSum[i] ?? 0) / n) * ((colSum[j] ?? 0) / n);
      observedWeighted += w * obs;
      expectedWeighted += w * exp;
    }
  }

  const qwk =
    expectedWeighted === 0
      ? observedWeighted === 0
        ? 1
        : null
      : 1 - observedWeighted / expectedWeighted;

  return {
    nPaired: n,
    exactAgreement: exact / n,
    withinOneAgreement: withinOne / n,
    qwk,
    referableAgreement: (tp + tn) / n,
    referableSensitivity: tp + fn > 0 ? tp / (tp + fn) : null,
    referableSpecificity: tn + fp > 0 ? tn / (tn + fp) : null,
    tp,
    tn,
    fp,
    fn,
    confusionMatrix: cm,
  };
}

export function buildGradesCsv(
  cases: readonly FundusCase[],
  gradesByImage: Record<string, ClinicianGradeRecord>,
): string {
  const header = [
    "doctor_id",
    "clinician_name",
    "user_email",
    "image_id",
    "patient_id",
    "eye",
    "age",
    "clinician_grade",
    "referable",
    "image_quality",
    "lesions",
    "ai_grade",
    "ai_confidence",
    "model_version",
    "comment",
    "modification_count",
    "graded_at",
  ];
  const escape = (v: string | number | boolean | null) =>
    `"${String(v ?? "").replaceAll('"', '""')}"`;
  const rows = [header.join(",")];
  for (const c of cases) {
    const g = gradesByImage[c.imageId];
    if (!g) continue;
    const ai = getAiScoreIfUnblinded(c.imageId, g);
    rows.push(
      [
        g.doctorId,
        g.clinicianName,
        g.userEmail ?? "",
        c.imageId,
        c.patientId,
        c.eye,
        c.age,
        g.imageQuality === "ungradable" ? "" : g.grade,
        g.imageQuality === "ungradable" ? "" : g.referable,
        g.imageQuality,
        g.lesions.join("; "),
        hasAiGrade(ai) ? ai.grade : ai ? "ungradable" : "",
        hasAiGrade(ai) ? ai.confidence.toFixed(3) : "",
        g.modelVersion ?? ai?.modelVersion ?? "",
        g.comment,
        g.modifications.length,
        g.gradedAt,
      ]
        .map(escape)
        .join(","),
    );
  }
  return rows.join("\n");
}
