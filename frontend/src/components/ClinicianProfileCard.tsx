import { useEffect, useState, type FormEvent } from "react";
import { Lock, Pencil, Save } from "lucide-react";
import { StepHeading } from "@/components/StepHeading";

interface ClinicianProfileCardProps {
  /** Values saved on the server. */
  savedName: string;
  savedDoctorId: string;
  /** True when both are saved on the server: grading is unlocked. */
  saved: boolean;
  email: string;
  onSave: (fullName: string, doctorId: string) => Promise<void>;
  /** Editing re-locks grading until the new values are saved (or the edit is cancelled). */
  onEditingChange?: (editing: boolean) => void;
  compact?: boolean;
}

/**
 * Step 1: who is grading. Name and doctor ID are stored on the account and recorded, with the
 * sign-in email, on every grade. Grading stays locked until they are saved.
 */
export function ClinicianProfileCard({
  savedName,
  savedDoctorId,
  saved,
  email,
  onSave,
  onEditingChange,
  compact = false,
}: ClinicianProfileCardProps) {
  const [editing, setEditing] = useState(!saved);
  const [name, setName] = useState(savedName);
  const [doctorId, setDoctorId] = useState(savedDoctorId);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!editing) {
      setName(savedName);
      setDoctorId(savedDoctorId);
    }
  }, [savedName, savedDoctorId, editing]);

  useEffect(() => {
    if (!saved) setEditing(true);
  }, [saved]);

  useEffect(() => {
    onEditingChange?.(editing && saved);
  }, [editing, saved, onEditingChange]);

  const filled = name.trim().length > 0 && doctorId.trim().length > 0;
  const changed = name.trim() !== savedName.trim() || doctorId.trim() !== savedDoctorId.trim();
  const canSave = filled && (changed || !saved) && !busy;

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!canSave) return;
    setBusy(true);
    setError("");
    try {
      await onSave(name.trim(), doctorId.trim());
      setEditing(false);
    } catch {
      setError("Couldn't save your details. Check your connection and try again.");
    } finally {
      setBusy(false);
    }
  };

  const input =
    "w-full rounded-md border border-border bg-background px-2.5 py-1.5 text-sm text-foreground focus:outline-none focus:ring-2 focus:ring-ring disabled:cursor-not-allowed disabled:opacity-70";

  if (!editing) {
    return (
      <div
        className="space-y-2 rounded-xl border border-border bg-card p-3"
        data-testid="profile-summary"
      >
        <StepHeading step="1" title="Your details" state="done" level={3} />
        <dl className="space-y-1 text-xs">
          <div className="flex justify-between gap-2">
            <dt className="text-muted-foreground">Name</dt>
            <dd className="truncate font-medium text-foreground">{savedName}</dd>
          </div>
          <div className="flex justify-between gap-2">
            <dt className="text-muted-foreground">Doctor ID</dt>
            <dd className="truncate font-mono text-foreground">{savedDoctorId}</dd>
          </div>
          <div className="flex justify-between gap-2">
            <dt className="text-muted-foreground">Signed in as</dt>
            <dd className="truncate text-foreground">{email}</dd>
          </div>
        </dl>
        <button
          type="button"
          onClick={() => setEditing(true)}
          className="inline-flex items-center gap-1.5 text-xs font-medium text-primary hover:underline"
        >
          <Pencil className="h-3.5 w-3.5" aria-hidden="true" /> Edit details
        </button>
      </div>
    );
  }

  return (
    <form
      onSubmit={(e) => void submit(e)}
      className={`space-y-3 rounded-xl border-2 border-primary/60 bg-card ${compact ? "p-3" : "p-5"}`}
      aria-label="Your details"
    >
      <StepHeading
        step="1"
        title="Your details"
        level={compact ? 3 : 2}
        hint="Saved with every grade you submit, together with your sign-in email and the AI model version."
      />
      <div className={compact ? "space-y-2" : "grid gap-3 sm:grid-cols-2"}>
        <label className="block space-y-1 text-xs text-muted-foreground">
          <span className="font-semibold text-foreground">Clinician name</span>
          <input
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g. Dr. Patel"
            autoComplete="name"
            required
            className={input}
          />
        </label>
        <label className="block space-y-1 text-xs text-muted-foreground">
          <span className="font-semibold text-foreground">Doctor ID</span>
          <input
            type="text"
            value={doctorId}
            onChange={(e) => setDoctorId(e.target.value)}
            placeholder="e.g. DR-001"
            required
            className={`${input} font-mono`}
          />
        </label>
      </div>
      <p className="text-xs text-muted-foreground">
        Signed in as <span className="font-medium text-foreground">{email}</span>
      </p>
      {error && (
        <p role="alert" className="text-xs font-medium text-destructive">
          {error}
        </p>
      )}
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="submit"
          disabled={!canSave}
          className="inline-flex items-center gap-1.5 rounded-lg bg-primary px-4 py-2 text-sm font-semibold text-primary-foreground hover:opacity-90 disabled:opacity-40"
        >
          <Save className="h-4 w-4" aria-hidden="true" />
          {busy ? "Saving…" : "Save details"}
        </button>
        {saved && (
          <button
            type="button"
            onClick={() => {
              setName(savedName);
              setDoctorId(savedDoctorId);
              setEditing(false);
            }}
            className="rounded-lg border border-border px-3 py-2 text-sm text-foreground hover:bg-secondary"
          >
            Cancel
          </button>
        )}
        {!saved && (
          <span className="inline-flex items-center gap-1 text-xs text-muted-foreground">
            <Lock className="h-3.5 w-3.5" aria-hidden="true" /> Grading unlocks after you save.
          </span>
        )}
      </div>
    </form>
  );
}
