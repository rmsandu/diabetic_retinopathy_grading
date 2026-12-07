import { supabase } from "@/integrations/supabase/client";
import type {
  AiScoreRecord,
  ClinicianGradeRecord,
  DRGrade,
  EyeSide,
  FundusCase,
  GradeModification,
  ImageQuality,
} from "@/lib/dr-data";

export interface WorkbenchData {
  userId: string;
  isAdmin: boolean;
  fullName: string;
  doctorId: string;
  cases: FundusCase[];
  grades: Record<string, ClinicianGradeRecord>;
  aiScores: Record<string, AiScoreRecord>;
}

const toEye = (v: string | null): EyeSide => (v === "left" || v === "right" ? v : "unknown");
const toQuality = (v: string): ImageQuality =>
  v === "adequate" || v === "ungradable" ? v : "good";

export async function fetchWorkbench(): Promise<WorkbenchData> {
  const { data: userData, error: userErr } = await supabase.auth.getUser();
  if (userErr || !userData.user) throw new Error("Not signed in");
  const userId = userData.user.id;

  const [casesRes, gradesRes, modsRes, aiRes, profileRes, roleRes] = await Promise.all([
    supabase.from("cases").select("*").order("is_sample").order("image_id"),
    supabase.from("grades").select("*").eq("user_id", userId),
    supabase.from("grade_modifications").select("*").eq("user_id", userId).order("created_at"),
    supabase.from("ai_scores").select("*"),
    supabase.from("profiles").select("full_name, doctor_id").eq("id", userId).maybeSingle(),
    supabase.rpc("has_role", { _user_id: userId, _role: "admin" }),
  ]);
  for (const r of [casesRes, gradesRes, modsRes, aiRes, profileRes]) {
    if (r.error) throw new Error(r.error.message);
  }

  const caseRows = casesRes.data ?? [];
  const paths = caseRows.map((c) => c.storage_path).filter((p): p is string => Boolean(p));
  const signed: Record<string, string> = {};
  if (paths.length > 0) {
    const { data: urls } = await supabase.storage.from("fundus-images").createSignedUrls(paths, 3600);
    for (const u of urls ?? []) if (u.path && u.signedUrl) signed[u.path] = u.signedUrl;
  }

  const cases: FundusCase[] = caseRows.map((c) => ({
    imageId: c.image_id,
    patientId: c.patient_id ?? "—",
    eye: toEye(c.eye),
    age: c.age,
    imageUrl: (c.storage_path ? signed[c.storage_path] : c.image_url) ?? "",
    ...(c.split ? { split: c.split } : {}),
  }));

  const modsByImage: Record<string, GradeModification[]> = {};
  for (const m of modsRes.data ?? []) {
    const list = (modsByImage[m.image_id] ??= []);
    list.push({
      timestamp: m.created_at,
      doctorId: m.doctor_id,
      clinicianName: m.clinician_name,
      grade: (m.grade ?? 0) as DRGrade,
      lesions: m.lesions,
      imageQuality: toQuality(m.image_quality),
      referable: m.referable ?? false,
      comment: m.comment,
    });
  }

  const grades: Record<string, ClinicianGradeRecord> = {};
  for (const g of gradesRes.data ?? []) {
    grades[g.image_id] = {
      imageId: g.image_id,
      doctorId: g.doctor_id,
      clinicianName: g.clinician_name,
      grade: (g.grade ?? 0) as DRGrade,
      lesions: g.lesions,
      imageQuality: toQuality(g.image_quality),
      referable: g.referable ?? false,
      comment: g.comment,
      gradedAt: g.graded_at,
      modifications: modsByImage[g.image_id] ?? [],
    };
  }

  const aiScores: Record<string, AiScoreRecord> = {};
  for (const a of aiRes.data ?? []) {
    aiScores[a.image_id] = {
      imageId: a.image_id,
      grade: a.grade as DRGrade,
      confidence: a.confidence,
      modelVersion: a.model_version,
    };
  }

  return {
    userId,
    isAdmin: roleRes.data === true,
    fullName: profileRes.data?.full_name ?? "",
    doctorId: profileRes.data?.doctor_id ?? "",
    cases,
    grades,
    aiScores,
  };
}

export async function saveGradeRecord(userId: string, record: ClinicianGradeRecord): Promise<void> {
  const ungradable = record.imageQuality === "ungradable";
  const row = {
    image_id: record.imageId,
    user_id: userId,
    doctor_id: record.doctorId,
    clinician_name: record.clinicianName,
    image_quality: record.imageQuality,
    grade: ungradable ? null : record.grade,
    lesions: record.lesions,
    referable: ungradable ? null : record.referable,
    comment: record.comment,
    graded_at: record.gradedAt,
  };
  const { error } = await supabase.from("grades").upsert(row, { onConflict: "image_id,user_id" });
  if (error) throw new Error(error.message);
  const { graded_at: _ignored, ...mod } = row;
  const { error: modErr } = await supabase
    .from("grade_modifications")
    .insert({ ...mod, created_at: record.gradedAt });
  if (modErr) throw new Error(modErr.message);
}

export async function saveProfile(userId: string, fullName: string, doctorId: string): Promise<void> {
  const { error } = await supabase
    .from("profiles")
    .upsert({ id: userId, full_name: fullName.trim(), doctor_id: doctorId.trim() });
  if (error) throw new Error(error.message);
}

export interface TruthRow {
  imageId: string;
  drGrade: DRGrade;
  dmeRisk: number | null;
}

export async function fetchGroundTruth(): Promise<TruthRow[]> {
  const { data, error } = await supabase.from("ground_truth").select("*");
  if (error) throw new Error(error.message);
  return (data ?? []).map((r) => ({
    imageId: r.image_id,
    drGrade: r.dr_grade as DRGrade,
    dmeRisk: r.dme_risk,
  }));
}

/** Parses the IDRiD disease-grading CSV ("Image name, Retinopathy grade, Risk of macular edema"). */
export function parseIdridLabels(csv: string): TruthRow[] {
  const lines = csv.split(/\r?\n/).filter((l) => l.trim().length > 0);
  const header = (lines[0] ?? "").split(",").map((h) => h.trim().toLowerCase());
  const nameIdx = header.findIndex((h) => h.includes("image"));
  const gradeIdx = header.findIndex((h) => h.includes("retinopathy"));
  const dmeIdx = header.findIndex((h) => h.includes("edema") || h.includes("oedema"));
  if (nameIdx < 0 || gradeIdx < 0) throw new Error("CSV needs 'Image name' and 'Retinopathy grade' columns.");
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
