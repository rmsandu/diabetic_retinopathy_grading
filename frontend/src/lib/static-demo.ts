/**
 * The backend of the public GitHub Pages demo, in the browser (VITE_STATIC_DEMO=1, see
 * api-client.ts). Pages serves only files, so there is no server, database or model here:
 *
 *   demo/demo.json   the photos' metadata, the AI scores (computed in advance with the same model
 *                    and pipeline as the workbench) and the IDRiD reference grades
 *                    (scripts/build_pages_demo.py)
 *   demo/images/     the resized IDRiD photos
 *   localStorage     the visitor: one guest clinician per browser, with their grades and history
 *
 * It answers the same routes, with the same response shapes, as api/data.py. Blinding is kept as
 * in the workbench (an AI score and the reference grade only after your own grade), but here the
 * browser enforces it, so it is a teaching aid, not a safeguard: everything is in demo.json.
 */
import { ApiError, type SessionUser } from "@/lib/api-client";
import type {
  AiScoreRecord,
  ClinicianGradeRecord,
  DRGrade,
  FundusCase,
  GradeModification,
  ImageQuality,
  ReferenceGrade,
} from "@/lib/dr-data";
import type { WorkbenchData } from "@/lib/workbench-data";

export interface DemoCase extends Omit<FundusCase, "imageUrl"> {
  /** Path of the photo, relative to demo/. */
  image: string;
  patientIdSynthetic?: boolean;
  ageSynthetic?: boolean;
}

export interface DemoBundle {
  modelVersion: string;
  cases: DemoCase[];
  aiScores: Record<string, AiScoreRecord>;
  reference: Record<string, ReferenceGrade>;
}

interface GradeBody {
  grade: DRGrade;
  lesions?: string[];
  imageQuality: ImageQuality;
  referable?: boolean;
  comment?: string;
  gradedAt?: string | null;
}

export const DEMO_TOKEN = "static-demo";
const USER_KEY = "dr_demo_user";
const GRADES_KEY = "dr_demo_grades";
const demoRoot = (): string => `${import.meta.env.BASE_URL}demo/`;

let bundle: Promise<DemoBundle> | undefined;

function loadBundle(): Promise<DemoBundle> {
  bundle ??= fetch(`${demoRoot()}demo.json`).then(async (r) => {
    if (!r.ok) throw new ApiError(r.status, "The demo data could not be loaded. Reload the page.");
    return (await r.json()) as DemoBundle;
  });
  bundle.catch(() => (bundle = undefined)); // let a reload of the page try again
  return bundle;
}

/** Tests only: forget the loaded demo.json. */
export function resetStaticDemo(): void {
  bundle = undefined;
}

function readJson<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

function guest(): SessionUser | null {
  return readJson<SessionUser | null>(USER_KEY, null);
}

function signedIn(token: string | null): SessionUser {
  const user = guest();
  if (token !== DEMO_TOKEN || !user) throw new ApiError(401, "Sign in first.");
  return user;
}

function newGuest(): SessionUser {
  const bytes = crypto.getRandomValues(new Uint8Array(4));
  const tag = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  const user: SessionUser = {
    id: `guest-${tag}`,
    email: `guest-${tag}@guest.demo`,
    role: "clinician",
    fullName: `Guest ${tag}`,
    doctorId: `GUEST-${tag.toUpperCase()}`,
  };
  localStorage.setItem(USER_KEY, JSON.stringify(user));
  return user;
}

function body<T>(init: RequestInit): T {
  return JSON.parse(typeof init.body === "string" ? init.body : "{}") as T;
}

function only<T>(
  ids: Set<string>,
  rows: Record<string, T>,
  keep: (row: T) => boolean = () => true,
) {
  return Object.fromEntries(
    Object.entries(rows).filter(([id, row]) => ids.has(id) && keep(row)),
  ) as Record<string, T>;
}

async function workbench(user: SessionUser): Promise<WorkbenchData> {
  const data = await loadBundle();
  const grades = readJson<Record<string, ClinicianGradeRecord>>(GRADES_KEY, {});
  const graded = new Set(Object.keys(grades));
  return {
    userId: user.id,
    isAdmin: false,
    email: user.email,
    fullName: user.fullName,
    doctorId: user.doctorId,
    profileComplete: Boolean(user.fullName.trim() && user.doctorId.trim()),
    cases: data.cases.map(({ image, ...c }) => ({ ...c, imageUrl: demoRoot() + image })),
    grades,
    // Blinding, as in api/data.py: the AI score and the reference grade only after your grade.
    aiScores: only(graded, data.aiScores, (s) => s.grade !== null),
    aiUngradable: only(graded, data.aiScores, (s) => s.grade === null),
    referenceGrades: only(graded, data.reference),
  };
}

async function saveGrade(user: SessionUser, imageId: string, b: GradeBody): Promise<void> {
  const data = await loadBundle();
  if (!data.cases.some((c) => c.imageId === imageId)) throw new ApiError(404, "Unknown image.");
  if (!user.fullName.trim() || !user.doctorId.trim())
    throw new ApiError(409, "Save your name and doctor ID first.");
  const ungradable = b.imageQuality === "ungradable";
  const when = b.gradedAt ?? new Date().toISOString();
  const fields = {
    doctorId: user.doctorId,
    clinicianName: user.fullName,
    grade: (ungradable ? 0 : b.grade) as DRGrade,
    lesions: b.lesions ?? [],
    imageQuality: b.imageQuality,
    referable: ungradable ? false : Boolean(b.referable),
    comment: b.comment ?? "",
    userEmail: user.email,
    modelVersion: data.aiScores[imageId]?.modelVersion ?? data.modelVersion,
  };
  const grades = readJson<Record<string, ClinicianGradeRecord>>(GRADES_KEY, {});
  const history: GradeModification[] = grades[imageId]?.modifications ?? [];
  grades[imageId] = {
    imageId,
    ...fields,
    gradedAt: when,
    modifications: [...history, { timestamp: when, ...fields }],
  };
  localStorage.setItem(GRADES_KEY, JSON.stringify(grades));
}

/** Answers one API call (path as in api-client: "/workbench", "/grades/ID", ...). */
export async function staticFetch<T>(
  path: string,
  init: RequestInit,
  token: string | null,
): Promise<T> {
  const method = (init.method ?? "GET").toUpperCase();
  const route = `${method} ${path.split("?")[0]}`;
  const grade = /^PUT \/grades\/(.+)$/.exec(route);
  let out: unknown;
  if (route === "GET /config") {
    const data = await loadBundle().catch(() => null);
    out = {
      googleClientId: null,
      passwordSignup: false,
      modelVersion: data?.modelVersion ?? null,
      demo: true,
    };
  } else if (route === "POST /auth/demo") {
    out = { token: DEMO_TOKEN, user: guest() ?? newGuest() };
  } else if (route === "GET /auth/me") {
    out = signedIn(token);
  } else if (route === "PUT /me/profile") {
    const p = body<{ fullName?: string; doctorId?: string }>(init);
    const user = {
      ...signedIn(token),
      fullName: (p.fullName ?? "").trim(),
      doctorId: (p.doctorId ?? "").trim(),
    };
    localStorage.setItem(USER_KEY, JSON.stringify(user));
    out = user;
  } else if (route === "GET /workbench") {
    out = await workbench(signedIn(token));
  } else if (grade) {
    await saveGrade(signedIn(token), decodeURIComponent(grade[1] ?? ""), body<GradeBody>(init));
    out = { saved: true };
  } else if (route === "POST /score") {
    signedIn(token);
    out = { scored: 0, remaining: 0, failed: [] }; // every photo is scored in advance
  } else if (/^POST \/auth\/(login|register|google)$/.test(route)) {
    throw new ApiError(403, "This demo has no accounts: use “Try the demo as a guest”.");
  } else if (route.endsWith(" /ground-truth") || route.startsWith("POST /admin/")) {
    throw new ApiError(403, "Admins only.");
  } else {
    throw new ApiError(404, `Not part of the demo: ${route}`);
  }
  return out as T;
}
