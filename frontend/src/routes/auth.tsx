import { createFileRoute, useNavigate } from "@tanstack/react-router";
import { type FormEvent, useEffect, useRef, useState } from "react";
import {
  currentUser,
  fetchAuthConfig,
  signIn,
  signInAsGuest,
  signInWithGoogle,
  signUp,
} from "@/lib/api-client";

interface GoogleId {
  initialize: (o: { client_id: string; callback: (r: { credential: string }) => void }) => void;
  renderButton: (el: HTMLElement, o: Record<string, unknown>) => void;
}

/** Load Google Identity Services once; resolves with google.accounts.id. */
function loadGoogleIdentity(): Promise<GoogleId> {
  const w = window as unknown as { google?: { accounts?: { id?: GoogleId } } };
  if (w.google?.accounts?.id) return Promise.resolve(w.google.accounts.id);
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "https://accounts.google.com/gsi/client";
    script.async = true;
    script.onload = () =>
      w.google?.accounts?.id ? resolve(w.google.accounts.id) : reject(new Error("no gsi"));
    script.onerror = () => reject(new Error("Google sign-in could not load (offline?)."));
    document.head.appendChild(script);
  });
}

export const Route = createFileRoute("/auth")({
  head: () => ({
    meta: [
      { title: "Sign in — AI Assisted Workflow for Retina Diseases" },
      {
        name: "description",
        content: "Clinician sign-in for the blinded IDRiD diabetic retinopathy grading workbench.",
      },
      { property: "og:title", content: "Sign in — AI Assisted Workflow for Retina Diseases" },
      { property: "og:description", content: "Clinician sign-in for blinded DR grading." },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary" },
    ],
  }),
  component: AuthPage,
});

function AuthPage() {
  const navigate = useNavigate();
  const [mode, setMode] = useState<"signin" | "signup">("signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [googleReady, setGoogleReady] = useState(false);
  const [passwordSignup, setPasswordSignup] = useState(false);
  const [showPassword, setShowPassword] = useState(false);
  const [demo, setDemo] = useState(false);
  const googleButton = useRef<HTMLDivElement>(null);

  useEffect(() => {
    currentUser().then((u) => {
      if (u) void navigate({ to: "/workbench", replace: true });
    });
  }, [navigate]);

  // Google sign-in when the server has a client ID; email + password stays as the offline fallback.
  useEffect(() => {
    let cancelled = false;
    void (async () => {
      const cfg = await fetchAuthConfig();
      if (cancelled) return;
      setPasswordSignup(cfg.passwordSignup);
      setDemo(Boolean(cfg.demo));
      if (!cfg.googleClientId) {
        // The public demo has no accounts to sign in to: only the guest button.
        if (!cfg.demo) setShowPassword(true);
        return;
      }
      try {
        const gid = await loadGoogleIdentity();
        if (cancelled || !googleButton.current) return;
        gid.initialize({
          client_id: cfg.googleClientId,
          callback: ({ credential }) => {
            setError("");
            signInWithGoogle(credential)
              .then(() => navigate({ to: "/workbench", replace: true }))
              .catch((err: unknown) =>
                setError(err instanceof Error ? err.message : "Google sign-in failed."),
              );
          },
        });
        gid.renderButton(googleButton.current, {
          theme: "outline",
          size: "large",
          width: 300,
          text: "signin_with",
        });
        setGoogleReady(true);
      } catch (err) {
        setShowPassword(true);
        setError(err instanceof Error ? err.message : "Google sign-in could not load.");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [navigate]);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      if (mode === "signin") await signIn(email, password);
      else await signUp(email, password);
      void navigate({ to: "/workbench", replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Sign-in failed.");
      setBusy(false);
    }
  };

  const tryAsGuest = async () => {
    setBusy(true);
    setError("");
    try {
      await signInAsGuest();
      void navigate({ to: "/workbench", replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : "The demo could not start.");
      setBusy(false);
    }
  };

  const input =
    "h-10 w-full rounded-md border border-border bg-background px-3 text-sm text-foreground placeholder:text-muted-foreground";

  return (
    <main className="flex min-h-dvh items-center justify-center bg-background px-4">
      <div className="w-full max-w-sm space-y-6 rounded-2xl border border-border bg-card p-8 text-center">
        <div>
          <p className="text-[11px] font-medium uppercase tracking-wider text-primary">
            IDRiD · Blinded grading
          </p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-foreground">
            AI Assisted Workflow for Retina Diseases
          </h1>
          <p className="mt-2 text-sm font-medium text-foreground">
            Grade a colour fundus photograph on the 5-stage ICDR scale.
          </p>
          <p className="mt-1 text-sm text-muted-foreground">
            Sign in to start. The AI grade stays hidden until you save your own grade.
          </p>
        </div>
        {demo && (
          <div className="space-y-2">
            <button
              type="button"
              disabled={busy}
              onClick={() => void tryAsGuest()}
              className="inline-flex h-10 w-full items-center justify-center rounded-md bg-primary px-3 text-sm font-semibold text-primary-foreground disabled:opacity-60"
            >
              Try the demo as a guest
            </button>
            <p className="text-xs text-muted-foreground">
              Public demo: no account needed. Your grades are saved only in this browser. After each
              grade you see the AI result and the IDRiD reference grade.
            </p>
          </div>
        )}
        <div
          ref={googleButton}
          data-testid="google-signin"
          className="flex min-h-0 justify-center"
        />
        {googleReady && !showPassword && (
          <button
            type="button"
            onClick={() => setShowPassword(true)}
            className="text-xs text-muted-foreground underline"
          >
            Use email and password instead
          </button>
        )}
        {showPassword && (
          <>
            <form onSubmit={(e) => void submit(e)} className="space-y-3 text-left">
              <input
                type="email"
                required
                autoComplete="email"
                placeholder="Email"
                aria-label="Email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className={input}
              />
              <input
                type="password"
                required
                minLength={8}
                autoComplete={mode === "signin" ? "current-password" : "new-password"}
                placeholder="Password (min. 8 characters)"
                aria-label="Password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className={input}
              />
              <button
                type="submit"
                disabled={busy}
                className="inline-flex h-10 w-full items-center justify-center rounded-md bg-primary px-3 text-sm font-semibold text-primary-foreground disabled:opacity-60"
              >
                {mode === "signin" ? "Sign in" : "Create account"}
              </button>
            </form>
            {passwordSignup && (
              <button
                type="button"
                onClick={() => {
                  setMode(mode === "signin" ? "signup" : "signin");
                  setError("");
                }}
                className="text-xs text-muted-foreground underline"
              >
                {mode === "signin" ? "No account yet? Create one" : "Have an account? Sign in"}
              </button>
            )}
          </>
        )}
        {error && (
          <p role="alert" className="text-sm text-destructive">
            {error}
          </p>
        )}
      </div>
    </main>
  );
}
