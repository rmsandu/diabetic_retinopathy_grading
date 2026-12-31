/**
 * Client for the workbench backend (FastAPI + PostgreSQL, repo rmsandu/diabetic_retinopathy_grading).
 * Replaces the Supabase client: the same backend runs on a laptop, a hospital server or the cloud.
 *
 * VITE_API_URL sets the backend address. Default "/api": the UI is served by the backend itself
 * (one URL, e.g. Cloud Run or http://localhost:8080). For `vite dev`, set VITE_API_URL=http://localhost:8080/api.
 * The session token lives in localStorage, so it survives reloads; it expires after 12 hours.
 *
 * VITE_STATIC_DEMO=1 builds the public GitHub Pages demo: there is no backend, and every call is
 * answered in the browser by lib/static-demo.ts (photos, AI scores and reference grades from a
 * static file, the visitor's grades in localStorage).
 */

export const API_URL = (import.meta.env["VITE_API_URL"] ?? "/api").replace(/\/$/, "");
export const STATIC_DEMO = import.meta.env["VITE_STATIC_DEMO"] === "1";
const TOKEN_KEY = "dr_workbench_token";

export interface SessionUser {
  id: string;
  email: string;
  role: "admin" | "clinician";
  fullName: string;
  doctorId: string;
}

type Listener = (signedIn: boolean) => void;
const listeners = new Set<Listener>();

const storage = (): Storage | null => (typeof window === "undefined" ? null : window.localStorage);

export function getToken(): string | null {
  return storage()?.getItem(TOKEN_KEY) ?? null;
}

function setToken(token: string | null): void {
  const s = storage();
  if (!s) return;
  if (token) s.setItem(TOKEN_KEY, token);
  else s.removeItem(TOKEN_KEY);
  for (const l of listeners) l(Boolean(token));
}

/** Called on sign-in and sign-out; returns an unsubscribe function. */
export function onAuthChange(listener: Listener): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

export async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getToken();
  if (STATIC_DEMO) {
    // A separate chunk, fetched only by the demo build (the workbench build carries it unused).
    const { staticFetch } = await import("@/lib/static-demo");
    return staticFetch<T>(path, init, token);
  }
  const headers = new Headers(init.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, { ...init, headers });
  } catch {
    throw new ApiError(0, `Cannot reach the backend at ${API_URL}. Is it running?`);
  }
  if (res.status === 401 && token) setToken(null);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const detail =
      typeof body?.detail === "string" ? body.detail : `Request failed (${res.status})`;
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

interface AuthResponse {
  token: string;
  user: SessionUser;
}

export async function signIn(email: string, password: string): Promise<SessionUser> {
  const r = await apiFetch<AuthResponse>("/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
  setToken(r.token);
  return r.user;
}

export async function signUp(email: string, password: string, fullName = ""): Promise<SessionUser> {
  const r = await apiFetch<AuthResponse>("/auth/register", {
    method: "POST",
    body: JSON.stringify({ email, password, full_name: fullName }),
  });
  setToken(r.token);
  return r.user;
}

/** Exchange a Google Identity Services ID token for a workbench session (verified server-side). */
export async function signInWithGoogle(credential: string): Promise<SessionUser> {
  const r = await apiFetch<AuthResponse>("/auth/google", {
    method: "POST",
    body: JSON.stringify({ credential }),
  });
  setToken(r.token);
  return r.user;
}

/** Public demo only: a guest clinician, no account needed. */
export async function signInAsGuest(): Promise<SessionUser> {
  const r = await apiFetch<AuthResponse>("/auth/demo", { method: "POST" });
  setToken(r.token);
  return r.user;
}

export interface AuthConfig {
  googleClientId: string | null;
  passwordSignup: boolean;
  /** Public demo: the sign-in page offers "Try the demo as a guest" instead of accounts. */
  demo?: boolean;
  /** Version of the model the server runs (run name @ weights hash); null if unknown. */
  modelVersion?: string | null;
}

export async function fetchAuthConfig(): Promise<AuthConfig> {
  try {
    return await apiFetch<AuthConfig>("/config");
  } catch {
    return { googleClientId: null, passwordSignup: false, modelVersion: null, demo: false };
  }
}

export function signOut(): void {
  const g = (
    window as unknown as { google?: { accounts?: { id?: { disableAutoSelect?: () => void } } } }
  ).google;
  g?.accounts?.id?.disableAutoSelect?.();
  setToken(null);
}

/** The signed-in user, or null (no token, expired token, or backend unreachable). */
export async function currentUser(): Promise<SessionUser | null> {
  if (!getToken()) return null;
  try {
    return await apiFetch<SessionUser>("/auth/me");
  } catch {
    return null;
  }
}
