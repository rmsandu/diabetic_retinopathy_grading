import { useEffect, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  CircleCheck,
  ImageOff,
  Lock,
  Maximize,
  RotateCcw,
  TriangleAlert,
  X,
} from "lucide-react";
import * as DialogPrimitive from "@radix-ui/react-dialog";
import { Button } from "@/components/ui/button";
import { AiResultCard } from "@/components/AiResultCard";
import { GradeChip } from "@/components/GradeChip";
import { StepHeading } from "@/components/StepHeading";
import {
  DR_GRADES,
  DR_LABELS,
  LESION_OPTIONS,
  formatAuditTimestamp,
  getAiScoreIfUnblinded,
  getReferenceIfUnblinded,
  isReferable,
  recordGradeModification,
  type ClinicianGradeRecord,
  type DRGrade,
  type FundusCase,
  type ImageQuality,
} from "@/lib/dr-data";

interface FundusGradeViewProps {
  cases: readonly FundusCase[];
  selectedId: string;
  clinicianName: string;
  doctorId: string;
  gradesByImage: Record<string, ClinicianGradeRecord>;
  onSelectId: (id: string) => void;
  onSaveGrade: (record: ClinicianGradeRecord) => void;
  /** False until the clinician's name and doctor ID are saved (step 1). */
  canGrade?: boolean;
  lockedReason?: string;
}

export function FundusGradeView({
  cases,
  selectedId,
  clinicianName,
  doctorId,
  gradesByImage,
  onSelectId,
  onSaveGrade,
  canGrade = true,
  lockedReason = "Save your name and doctor ID (step 1) to start grading.",
}: FundusGradeViewProps) {
  const currentIdx = Math.max(
    0,
    cases.findIndex((c) => c.imageId === selectedId),
  );
  const activeCase = cases[currentIdx] ?? cases[0];
  const existing = activeCase ? gradesByImage[activeCase.imageId] : undefined;

  const [fullscreen, setFullscreen] = useState(false);
  const fullscreenTrigger = useRef<HTMLButtonElement>(null);
  const [zoom, setZoom] = useState(1);
  const [panX, setPanX] = useState(0);
  const [panY, setPanY] = useState(0);
  const [brightness, setBrightness] = useState(1);
  const [contrast, setContrast] = useState(1);
  const [greenChannel, setGreenChannel] = useState(false);

  const [grade, setGrade] = useState<DRGrade>(existing?.grade ?? 0);
  const [lesions, setLesions] = useState<string[]>(existing?.lesions ?? []);
  const [imageQuality, setImageQuality] = useState<ImageQuality>(existing?.imageQuality ?? "good");
  const [referable, setReferable] = useState<boolean>(existing?.referable ?? false);
  const [comment, setComment] = useState<string>(existing?.comment ?? "");
  const [saveError, setSaveError] = useState<string | null>(null);
  // Grading form open/closed per photo. Default: open until the photo has a saved grade, so a
  // graded photo shows its AI comparison right away; the clinician can toggle it at any time.
  const [formOpenById, setFormOpenById] = useState<Record<string, boolean>>({});

  useEffect(() => {
    setGrade(existing?.grade ?? 0);
    setLesions(existing?.lesions ?? []);
    setImageQuality(existing?.imageQuality ?? "good");
    setReferable(existing ? existing.referable : false);
    setComment(existing?.comment ?? "");
    setSaveError(null);
  }, [selectedId, existing]);

  if (!activeCase) return null;

  const isUngradable = imageQuality === "ungradable";
  const formOpen = formOpenById[activeCase.imageId] ?? !existing;
  const setFormOpen = (open: boolean) =>
    setFormOpenById((prev) => ({ ...prev, [activeCase.imageId]: open }));
  const revealedAi = getAiScoreIfUnblinded(activeCase.imageId, existing);
  const reference = getReferenceIfUnblinded(activeCase.imageId, existing);
  const ungradedNext = cases.find(
    (c) => c.imageId !== activeCase.imageId && !gradesByImage[c.imageId],
  );

  const resetView = () => {
    setZoom(1);
    setPanX(0);
    setPanY(0);
    setBrightness(1);
    setContrast(1);
    setGreenChannel(false);
  };

  const handleGradeChange = (nextGrade: DRGrade) => {
    if (isUngradable) return;
    setGrade(nextGrade);
    setReferable(isReferable(nextGrade));
  };

  const handleImageQualityChange = (nextQuality: ImageQuality) => {
    setImageQuality(nextQuality);
    setSaveError(null);
    if (nextQuality === "ungradable") {
      setGrade(0);
      setLesions([]);
      setReferable(false);
      setComment("");
    }
  };

  const toggleLesion = (item: string) => {
    if (isUngradable) return;
    setLesions((prev) => (prev.includes(item) ? prev.filter((x) => x !== item) : [...prev, item]));
  };

  const handleResetForm = () => {
    setGrade(0);
    setLesions([]);
    setImageQuality("good");
    setReferable(false);
    setComment("");
    setSaveError(null);
  };

  const handleSubmit = () => {
    if (!canGrade || !doctorId.trim()) {
      setSaveError(lockedReason);
      return;
    }
    setSaveError(null);
    const updated = recordGradeModification(existing, {
      imageId: activeCase.imageId,
      doctorId,
      clinicianName,
      grade,
      lesions,
      imageQuality,
      referable,
      comment,
    });
    onSaveGrade(updated);
    // Collapse the form so the AI comparison sits right under the saved grade, and bring the
    // grade summary and the AI result into view together (next to the photo on wide screens).
    setFormOpen(false);
    requestAnimationFrame(() =>
      document
        .getElementById("grade-panel")
        ?.scrollIntoView?.({ behavior: "smooth", block: "start" }),
    );
  };

  const filterCss = `${greenChannel ? "url(#red-free-green) " : ""}brightness(${brightness}) contrast(${contrast})`;

  const viewerControls = (
    <div className="space-y-2">
      <div className="grid grid-cols-2 gap-3 rounded-lg border border-border bg-card p-3 sm:grid-cols-4">
        <label className="space-y-1 text-xs text-muted-foreground">
          <span className="flex justify-between">
            Zoom <strong className="font-mono text-foreground">{zoom.toFixed(1)}×</strong>
          </span>
          <input
            type="range"
            min={1}
            max={3}
            step={0.1}
            value={zoom}
            onChange={(e) => setZoom(Number(e.target.value))}
            className="w-full accent-primary"
          />
        </label>
        <label className="space-y-1 text-xs text-muted-foreground">
          <span className="flex justify-between">
            Brightness{" "}
            <strong className="font-mono text-foreground">{brightness.toFixed(2)}</strong>
          </span>
          <input
            type="range"
            min={0.5}
            max={2}
            step={0.05}
            value={brightness}
            onChange={(e) => setBrightness(Number(e.target.value))}
            className="w-full accent-primary"
          />
        </label>
        <label className="space-y-1 text-xs text-muted-foreground">
          <span className="flex justify-between">
            Contrast <strong className="font-mono text-foreground">{contrast.toFixed(2)}</strong>
          </span>
          <input
            type="range"
            min={0.5}
            max={2}
            step={0.05}
            value={contrast}
            onChange={(e) => setContrast(Number(e.target.value))}
            className="w-full accent-primary"
          />
        </label>
        <label className="flex cursor-pointer items-center justify-between gap-2 rounded-md border border-border bg-secondary/50 px-2.5 py-1.5 text-xs text-foreground">
          <span>Green channel</span>
          <input
            type="checkbox"
            checked={greenChannel}
            onChange={(e) => setGreenChannel(e.target.checked)}
            className="h-4 w-4 accent-primary"
          />
        </label>
      </div>

      {zoom > 1.05 && (
        <div className="grid grid-cols-2 gap-3 rounded-lg border border-border bg-card px-3 py-2">
          <label className="space-y-1 text-xs text-muted-foreground">
            <span className="flex justify-between">
              Pan X <strong className="font-mono text-foreground">{panX}%</strong>
            </span>
            <input
              type="range"
              min={-35}
              max={35}
              step={1}
              value={panX}
              onChange={(e) => setPanX(Number(e.target.value))}
              className="w-full accent-primary"
            />
          </label>
          <label className="space-y-1 text-xs text-muted-foreground">
            <span className="flex justify-between">
              Pan Y <strong className="font-mono text-foreground">{panY}%</strong>
            </span>
            <input
              type="range"
              min={-35}
              max={35}
              step={1}
              value={panY}
              onChange={(e) => setPanY(Number(e.target.value))}
              className="w-full accent-primary"
            />
          </label>
        </div>
      )}
    </div>
  );

  return (
    <div className="space-y-4">
      <svg className="pointer-events-none absolute h-0 w-0" aria-hidden="true">
        <defs>
          <filter id="red-free-green">
            <feColorMatrix type="matrix" values="0 1 0 0 0  0 1 0 0 0  0 1 0 0 0  0 0 0 1 0" />
          </filter>
        </defs>
      </svg>

      <div className="grid min-w-0 grid-cols-1 gap-3 sm:flex sm:flex-wrap sm:items-center sm:justify-between">
        <div className="grid min-w-0 grid-cols-3 items-center gap-2 sm:flex sm:flex-wrap">
          <select
            aria-label="Active case"
            value={activeCase.imageId}
            onChange={(e) => onSelectId(e.target.value)}
            className="col-span-3 min-w-0 max-w-full rounded-md border border-border bg-card px-3 py-1.5 font-mono text-sm text-foreground focus:outline-none focus:ring-2 focus:ring-ring"
          >
            {cases.map((c) => (
              <option key={c.imageId} value={c.imageId}>
                {c.imageId}
                {c.eye !== "unknown" ? ` (${c.eye}` : " ("}
                {c.age !== null
                  ? `, age ${c.age})`
                  : c.split
                    ? `${c.eye !== "unknown" ? ", " : ""}${c.split})`
                    : ")"}
              </option>
            ))}
          </select>
          <span className="truncate rounded-md border border-border bg-secondary px-2.5 py-1 font-mono text-xs text-secondary-foreground">
            Patient: {activeCase.patientId}
          </span>
          <span className="rounded-md border border-border bg-secondary px-2.5 py-1 text-xs capitalize text-secondary-foreground">
            Eye: {activeCase.eye}
          </span>
          <span className="rounded-md border border-border bg-secondary px-2.5 py-1 font-mono text-xs text-secondary-foreground">
            Age: {activeCase.age ?? "—"}
          </span>
        </div>

        <div className="grid grid-cols-[auto_auto_minmax(0,1fr)] items-center gap-2 sm:flex">
          <button
            type="button"
            disabled={currentIdx === 0}
            onClick={() => {
              const prev = cases[currentIdx - 1];
              if (prev) onSelectId(prev.imageId);
            }}
            className="inline-flex items-center gap-1 rounded-md border border-border bg-card px-3 py-1.5 text-sm text-foreground hover:bg-secondary disabled:opacity-40"
          >
            <ChevronLeft className="h-4 w-4" /> Prev
          </button>
          <button
            type="button"
            disabled={currentIdx >= cases.length - 1}
            onClick={() => {
              const next = cases[currentIdx + 1];
              if (next) onSelectId(next.imageId);
            }}
            className="inline-flex items-center gap-1 rounded-md border border-border bg-card px-3 py-1.5 text-sm text-foreground hover:bg-secondary disabled:opacity-40"
          >
            Next <ChevronRight className="h-4 w-4" />
          </button>
          <button
            type="button"
            disabled={!ungradedNext}
            onClick={() => ungradedNext && onSelectId(ungradedNext.imageId)}
            className="rounded-md border border-primary/40 bg-primary/10 px-3 py-1.5 text-sm font-medium text-primary hover:bg-primary/20 disabled:opacity-40"
          >
            Next ungraded
          </button>
        </div>
      </div>

      <DialogPrimitive.Root open={fullscreen} onOpenChange={setFullscreen}>
        <DialogPrimitive.Portal>
          <DialogPrimitive.Overlay className="fixed inset-0 z-50 bg-canvas" />
          <DialogPrimitive.Content
            onCloseAutoFocus={(event) => {
              event.preventDefault();
              fullscreenTrigger.current?.focus();
            }}
            aria-describedby={undefined}
            className="fixed inset-0 z-50 flex h-dvh min-w-0 flex-col overflow-hidden bg-canvas text-foreground outline-none"
          >
            <header className="grid shrink-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-3 border-b border-border bg-background py-2 pl-[max(1rem,env(safe-area-inset-left))] pr-[max(1rem,env(safe-area-inset-right))] pt-[max(0.5rem,env(safe-area-inset-top))]">
              <div className="min-w-0">
                <DialogPrimitive.Title className="truncate text-sm font-semibold">
                  {activeCase.imageId} · {activeCase.eye} eye
                </DialogPrimitive.Title>
                <p className="truncate text-xs text-muted-foreground">
                  Patient {activeCase.patientId} · Age {activeCase.age ?? "—"}
                </p>
              </div>
              <div className="flex shrink-0 gap-2">
                <Button
                  type="button"
                  variant="outline"
                  size="icon"
                  className="h-11 w-11"
                  onClick={resetView}
                  aria-label="Reset view"
                  title="Reset view"
                >
                  <RotateCcw />
                </Button>
                <DialogPrimitive.Close asChild>
                  <Button
                    type="button"
                    variant="outline"
                    size="icon"
                    className="h-11 w-11"
                    aria-label="Exit full screen"
                    title="Exit full screen"
                  >
                    <X />
                  </Button>
                </DialogPrimitive.Close>
              </div>
            </header>
            <div className="flex min-h-0 min-w-0 flex-1 items-center justify-center overflow-hidden">
              <img
                src={activeCase.imageUrl}
                alt={`Full-screen fundus photograph ${activeCase.imageId} (${activeCase.eye} eye)`}
                draggable={false}
                style={{
                  filter: filterCss,
                  transform: `scale(${zoom}) translate(${-panX}%, ${-panY}%)`,
                }}
                className="h-full w-full object-contain transition-transform duration-150 motion-reduce:transition-none"
              />
            </div>
            <div className="max-h-[40dvh] shrink-0 overflow-y-auto border-t border-border bg-background px-[max(0.75rem,env(safe-area-inset-left))] py-3 pb-[max(0.75rem,env(safe-area-inset-bottom))]">
              <div className="mx-auto max-w-5xl">{viewerControls}</div>
            </div>
          </DialogPrimitive.Content>
        </DialogPrimitive.Portal>
      </DialogPrimitive.Root>

      <div className="grid min-w-0 grid-cols-1 gap-6 lg:grid-cols-12">
        <section className="min-w-0 space-y-3 lg:col-span-7">
          <div className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-2 sm:flex sm:justify-between">
            <h2 className="min-w-0 truncate text-base font-semibold text-foreground">
              Fundus Viewer
            </h2>
            <div className="flex shrink-0 items-center gap-2">
              <Button
                type="button"
                variant="outline"
                size="icon"
                className="h-11 w-11"
                onClick={resetView}
                aria-label="Reset view"
                title="Reset view"
              >
                <RotateCcw />
              </Button>
              <Button
                ref={fullscreenTrigger}
                type="button"
                variant="outline"
                className="h-11 px-3"
                onClick={() => setFullscreen(true)}
                aria-label="View image full screen"
                title="View image full screen"
              >
                <Maximize />
                <span className="hidden sm:inline">Full screen</span>
              </Button>
            </div>
          </div>

          {viewerControls}

          <div className="flex aspect-square max-h-[560px] w-full items-center justify-center overflow-hidden rounded-xl border border-border bg-canvas">
            <img
              src={activeCase.imageUrl}
              alt={`Fundus photograph ${activeCase.imageId} (${activeCase.eye} eye)`}
              style={{
                filter: filterCss,
                transform: `scale(${zoom}) translate(${-panX}%, ${-panY}%)`,
              }}
              className="h-full w-full object-contain transition-transform duration-150 motion-reduce:transition-none"
            />
          </div>
        </section>

        <section className="space-y-4 lg:col-span-5">
          <div
            id="grade-panel"
            className="flex scroll-mt-4 flex-col gap-5 rounded-xl border border-border bg-card p-4"
          >
            <StepHeading
              step="3"
              title="Grade the photo"
              state={canGrade ? "current" : "todo"}
              hint={
                formOpen
                  ? "Work through 3a–3e, then submit. The AI result appears in step 4."
                  : existing
                    ? "Your grade is saved. Open the form to change it."
                    : "Open the form to grade this photo."
              }
              action={
                <button
                  type="button"
                  onClick={() => setFormOpen(!formOpen)}
                  aria-expanded={formOpen}
                  aria-controls="grade-form"
                  className="inline-flex shrink-0 items-center gap-1 rounded-md border border-border bg-secondary/60 px-2.5 py-1 text-xs font-medium text-foreground transition-colors hover:bg-secondary"
                >
                  {formOpen ? (
                    <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  {formOpen ? "Hide form" : existing ? "Edit grade" : "Show form"}
                </button>
              }
            />

            {!formOpen && existing && (
              <div
                data-testid="grade-summary"
                className="flex flex-wrap items-center gap-x-3 gap-y-1.5 rounded-lg border border-border bg-background/50 px-3 py-2 text-xs text-muted-foreground"
              >
                <span className="font-medium text-foreground">Your grade</span>
                {existing.imageQuality === "ungradable" ? (
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-grade-2 px-2.5 py-0.5 font-semibold text-grade-foreground">
                    <ImageOff className="h-3.5 w-3.5" aria-hidden="true" /> Ungradable
                  </span>
                ) : (
                  <>
                    <GradeChip grade={existing.grade} />
                    <span>{existing.referable ? "Referable" : "Not referable"}</span>
                  </>
                )}
                <span>Quality: {existing.imageQuality}</span>
                <time dateTime={existing.gradedAt} className="font-mono">
                  {formatAuditTimestamp(existing.gradedAt)}
                </time>
              </div>
            )}

            <div id="grade-form" hidden={!formOpen} className="space-y-5">
              {!canGrade && (
                <p
                  role="status"
                  className="flex items-start gap-2 rounded-lg border border-primary/50 bg-primary/10 p-3 text-xs text-foreground"
                >
                  <Lock className="mt-0.5 h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
                  <span>{lockedReason}</span>
                </p>
              )}

              <div className="space-y-2">
                <StepHeading
                  step="3a"
                  level={3}
                  title="Image quality"
                  hint="Confirm the photograph can be graded before choosing a DR severity."
                />
                <select
                  aria-label="Image quality"
                  value={imageQuality}
                  onChange={(e) => handleImageQualityChange(e.target.value as ImageQuality)}
                  className="w-full rounded-lg border-2 border-primary/50 bg-background px-3 py-2.5 text-sm font-semibold text-foreground focus:outline-none focus:ring-2 focus:ring-ring"
                >
                  <option value="good">Good — suitable for grading</option>
                  <option value="adequate">Adequate — suitable for grading</option>
                  <option value="ungradable">Ungradable — grading not possible</option>
                </select>
              </div>

              {isUngradable && (
                <div
                  role="status"
                  className="flex items-start gap-2.5 rounded-lg border border-grade-2/60 bg-grade-2/10 p-3 text-sm"
                >
                  <ImageOff className="mt-0.5 h-5 w-5 shrink-0 text-grade-2" />
                  <div>
                    <p className="font-semibold text-foreground">Ungradable photograph</p>
                    <p className="mt-0.5 text-xs text-muted-foreground">
                      DR grade, lesions, referral, and comments are locked. Change image quality to
                      unlock them.
                    </p>
                  </div>
                </div>
              )}

              <fieldset disabled={isUngradable} className="space-y-5 disabled:opacity-50">
                <legend className="sr-only">Clinical DR grading details</legend>
                <div className="space-y-2">
                  <StepHeading
                    step="3b"
                    level={3}
                    title="DR severity (ICDR scale)"
                    hint="International Clinical Diabetic Retinopathy severity, grades 0–4."
                  />
                  <fieldset className="space-y-1.5">
                    <legend className="mb-1 text-xs font-medium text-muted-foreground">
                      International DR Severity Scale
                    </legend>
                    {DR_GRADES.map((g) => (
                      <label
                        key={g}
                        className={`flex items-center justify-between rounded-lg border px-3 py-2 text-sm transition-colors ${
                          isUngradable
                            ? "cursor-not-allowed border-border bg-background/40 text-muted-foreground"
                            : grade === g
                              ? "cursor-pointer border-primary bg-primary/10 text-foreground"
                              : "cursor-pointer border-border bg-background/40 text-muted-foreground hover:text-foreground"
                        }`}
                      >
                        <span className="flex items-center gap-2.5">
                          <input
                            type="radio"
                            name="dr-grade"
                            checked={!isUngradable && grade === g}
                            disabled={isUngradable}
                            onChange={() => handleGradeChange(g)}
                            className="accent-primary"
                          />
                          <span className="font-mono font-medium">{g}</span>
                          <span>{DR_LABELS[g]}</span>
                        </span>
                        {g >= 2 && (
                          <span className="text-[11px] text-muted-foreground">Referable</span>
                        )}
                      </label>
                    ))}
                  </fieldset>
                </div>

                <div className="space-y-2">
                  <StepHeading
                    step="3c"
                    level={3}
                    title="Lesions"
                    hint="Optional: tick what you see."
                  />
                  <div className="space-y-1.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <p className="text-xs font-medium text-muted-foreground">
                        Observed lesions ({lesions.length}/{LESION_OPTIONS.length})
                      </p>
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => setLesions([...LESION_OPTIONS])}
                          disabled={isUngradable || lesions.length === LESION_OPTIONS.length}
                          className="rounded border border-border bg-secondary/60 px-2 py-0.5 text-[11px] font-medium text-foreground transition-colors hover:bg-secondary disabled:cursor-not-allowed disabled:opacity-40"
                        >
                          Select all
                        </button>
                        <button
                          type="button"
                          onClick={() => setLesions([])}
                          disabled={isUngradable || lesions.length === 0}
                          className="rounded border border-border bg-secondary/60 px-2 py-0.5 text-[11px] font-medium text-foreground transition-colors hover:bg-secondary disabled:cursor-not-allowed disabled:opacity-40"
                        >
                          Deselect all
                        </button>
                      </div>
                    </div>
                    <div className="grid grid-cols-2 gap-1.5">
                      {LESION_OPTIONS.map((item) => (
                        <label
                          key={item}
                          className={`flex items-center gap-2 rounded-md border border-border/70 bg-background/40 px-2.5 py-1.5 text-xs text-foreground ${
                            isUngradable ? "cursor-not-allowed" : "cursor-pointer"
                          }`}
                        >
                          <input
                            type="checkbox"
                            checked={lesions.includes(item)}
                            disabled={isUngradable}
                            onChange={() => toggleLesion(item)}
                            className="accent-primary"
                          />
                          <span>{item}</span>
                        </label>
                      ))}
                    </div>
                  </div>
                </div>
              </fieldset>

              <div className="space-y-2">
                <StepHeading
                  step="3d"
                  level={3}
                  title="Referral"
                  hint="Set from the grade (2 or higher is referable); you can override it."
                />
                <label
                  aria-live="polite"
                  className={`flex items-center justify-between gap-3 rounded-xl border-2 p-4 transition-colors ${
                    isUngradable
                      ? "cursor-not-allowed border-border bg-secondary/40 opacity-70"
                      : referable
                        ? "cursor-pointer border-grade-3 bg-grade-3/15"
                        : "cursor-pointer border-grade-0/60 bg-grade-0/10"
                  }`}
                >
                  <span className="flex min-w-0 items-center gap-3">
                    {isUngradable ? (
                      <ImageOff className="h-8 w-8 shrink-0 text-muted-foreground" />
                    ) : referable ? (
                      <TriangleAlert className="h-8 w-8 shrink-0 text-grade-3" />
                    ) : (
                      <CircleCheck className="h-8 w-8 shrink-0 text-grade-0" />
                    )}
                    <span>
                      <span className="block text-lg font-extrabold uppercase tracking-wide text-foreground">
                        {isUngradable
                          ? "Referral not assessed"
                          : referable
                            ? "Referable DR"
                            : "Not referable DR"}
                      </span>
                      <span className="mt-0.5 block text-xs text-muted-foreground">
                        {isUngradable
                          ? "No referral decision while the image is ungradable"
                          : referable
                            ? "Referral indicated · DR grade 2 or higher"
                            : "Below the DR grade 2 referral threshold"}
                      </span>
                    </span>
                  </span>
                  <input
                    type="checkbox"
                    aria-label="Referable DR (grade 2 or higher)"
                    checked={referable}
                    disabled={isUngradable}
                    onChange={(e) => setReferable(e.target.checked)}
                    className="h-5 w-5 shrink-0 accent-primary disabled:cursor-not-allowed"
                  />
                </label>
              </div>

              <div className="space-y-2">
                <StepHeading step="3e" level={3} title="Comment and submit" />
                <label className="block space-y-1 text-xs text-muted-foreground">
                  <span>Clinical comment</span>
                  <textarea
                    rows={2}
                    value={comment}
                    disabled={isUngradable}
                    onChange={(e) => setComment(e.target.value)}
                    placeholder="Optional notes on macula, vessels, or image artefacts..."
                    className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm text-foreground placeholder:text-muted-foreground/70 disabled:cursor-not-allowed"
                  />
                </label>
                {saveError && (
                  <p role="alert" className="text-xs font-medium text-destructive">
                    {saveError}
                  </p>
                )}

                <div className="flex flex-col gap-2 sm:flex-row">
                  <button
                    type="button"
                    onClick={handleResetForm}
                    className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-border bg-secondary px-4 py-2.5 text-sm font-medium text-secondary-foreground transition-colors hover:bg-secondary/80"
                  >
                    <RotateCcw className="h-4 w-4" />
                    Reset
                  </button>
                  <button
                    type="button"
                    onClick={handleSubmit}
                    disabled={!canGrade}
                    className="flex-1 rounded-lg bg-primary px-4 py-2.5 text-sm font-semibold text-primary-foreground transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    {isUngradable
                      ? existing
                        ? "Update ungradable assessment"
                        : "Save ungradable assessment"
                      : existing
                        ? "Update grade & comparison"
                        : "Submit grade & reveal AI score"}
                  </button>
                </div>
              </div>
            </div>
          </div>

          <AiResultCard existing={existing} revealedAi={revealedAi} reference={reference} />

          {existing && existing.modifications.length > 0 && (
            <details className="group rounded-xl border border-border bg-card p-4">
              <summary className="flex cursor-pointer list-none items-center justify-between gap-2 [&::-webkit-details-marker]:hidden">
                <h3 className="text-sm font-semibold text-foreground">Saved modifications</h3>
                <span className="inline-flex items-center gap-1 font-mono text-xs text-muted-foreground">
                  {existing.modifications.length}{" "}
                  {existing.modifications.length === 1 ? "entry" : "entries"}
                  <ChevronDown
                    className="h-3.5 w-3.5 transition-transform group-open:rotate-180"
                    aria-hidden="true"
                  />
                </span>
              </summary>
              <ol className="mt-2.5 space-y-2">
                {[...existing.modifications].reverse().map((mod, idx) => {
                  const version = existing.modifications.length - idx;
                  return (
                    <li
                      key={`${mod.timestamp}-${version}`}
                      className="space-y-1 rounded-lg border border-border/70 bg-background/40 px-3 py-2 text-xs"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-mono font-medium text-foreground">
                          #{version} · Doctor ID: {mod.doctorId}
                        </span>
                        {mod.imageQuality === "ungradable" ? (
                          <span className="rounded-full bg-grade-2 px-2.5 py-0.5 font-semibold text-grade-foreground">
                            Ungradable · no DR grade
                          </span>
                        ) : (
                          <GradeChip grade={mod.grade} />
                        )}
                      </div>
                      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-0.5 text-[11px] text-muted-foreground">
                        <span>{mod.clinicianName}</span>
                        <time dateTime={mod.timestamp} className="font-mono">
                          {formatAuditTimestamp(mod.timestamp)}
                        </time>
                      </div>
                      {(mod.userEmail || mod.modelVersion) && (
                        <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-0.5 text-[11px] text-muted-foreground">
                          {mod.userEmail && <span className="truncate">{mod.userEmail}</span>}
                          {mod.modelVersion && (
                            <span
                              className="truncate font-mono"
                              title="Model of the AI score this grade is compared with"
                            >
                              {mod.modelVersion}
                            </span>
                          )}
                        </div>
                      )}
                    </li>
                  );
                })}
              </ol>
            </details>
          )}
        </section>
      </div>
    </div>
  );
}
