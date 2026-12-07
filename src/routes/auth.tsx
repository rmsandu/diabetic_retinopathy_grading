import { createFileRoute, useNavigate } from "@tanstack/react-router";
import { type FormEvent, useEffect, useState } from "react";
import { currentUser, signIn, signUp } from "@/lib/api-client";

export const Route = createFileRoute("/auth")({
  head: () => ({
    meta: [
      { title: "Sign in — AI Assisted Workflow for Retina Diseases" },
      { name: "description", content: "Clinician sign-in for the blinded IDRiD diabetic retinopathy grading workbench." },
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

  useEffect(() => {
    currentUser().then((u) => {
      if (u) void navigate({ to: "/workbench", replace: true });
    });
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

  const input =
    "h-10 w-full rounded-md border border-border bg-background px-3 text-sm text-foreground placeholder:text-muted-foreground";

  return (
    <main className="flex min-h-dvh items-center justify-center bg-background px-4">
      <div className="w-full max-w-sm space-y-6 rounded-2xl border border-border bg-card p-8 text-center">
        <div>
          <p className="text-[11px] font-medium uppercase tracking-wider text-primary">IDRiD · Blinded grading</p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-foreground">AI Assisted Workflow for Retina Diseases</h1>
          <p className="mt-2 text-sm text-muted-foreground">Sign in to grade fundus images. AI scores stay hidden until you save your own grade.</p>
        </div>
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
        {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
      </div>
    </main>
  );
}
