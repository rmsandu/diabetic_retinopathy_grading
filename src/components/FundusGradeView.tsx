import { useEffect, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  EyeOff,
  Maximize,
  RotateCcw,
  ShieldCheck,
  X,
} from "lucide-react";
import * as DialogPrimitive from "@radix-ui/react-dialog";
import { Button } from "@/components/ui/button";
import { AgreementBadge, GradeChip } from "@/components/GradeChip";
import {
  DR_GRADES,
  DR_LABELS,
  LESION_OPTIONS,
  formatAuditTimestamp,
  getAiScoreIfUnblinded,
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
}

export function FundusGradeView({
  cases,
  selectedId,
  clinicianName,
  doctorId,
  gradesByImage,
  onSelectId,
  onSaveGrade,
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

  useEffect(() => {
    setGrade(existing?.grade ?? 0);
    setLesions(existing?.lesions ?? []);
    setImageQuality(existing?.imageQuality ?? "good");
    setReferable(existing ? existing.referable : false);
    setComment(existing?.comment ?? "");
    setSaveError(null);
  }, [selectedId, existing]);

  if (!activeCase) return null;

  const revealedAi = getAiScoreIfUnblinded(activeCase.imageId, existing);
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
    setGrade(nextGrade);
    setReferable(isReferable(nextGrade));
  };

  const toggleLesion = (item: string) => {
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
    if (!doctorId.trim()) {
      setSaveError("Enter a Doctor ID in the sidebar before saving a grade.");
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
                {c.imageId} ({c.eye}, age {c.age})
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
            Age: {activeCase.age}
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
                  Patient {activeCase.patientId} · Age {activeCase.age}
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
          {existing && revealedAi ? (
            <div className="space-y-2.5 rounded-xl border border-primary/35 bg-card p-4">
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-foreground">
                  <ShieldCheck className="h-4 w-4 text-primary" /> AI Model Score Revealed
                </span>
                <AgreementBadge clinicianGrade={existing.grade} aiGrade={revealedAi.grade} />
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                <span className="font-medium text-foreground">Your grade:</span>
                <GradeChip grade={existing.grade} />
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                <span className="font-medium text-foreground">AI grade:</span>
                <GradeChip grade={revealedAi.grade} />
              </div>
              <p className="font-mono text-xs text-muted-foreground">
                Confidence: {(revealedAi.confidence * 100).toFixed(1)}% · Model:{" "}
                {revealedAi.modelVersion} · AI Referable:{" "}
                {isReferable(revealedAi.grade) ? "Yes" : "No"}
              </p>
              <p className="text-[11px] text-muted-foreground">
                Research comparison aid only — not a validated clinical diagnostic device.
              </p>
            </div>
          ) : (
            <div className="flex items-start gap-2.5 rounded-xl border border-dashed border-border bg-card/60 p-3.5 text-sm text-muted-foreground">
              <EyeOff className="mt-0.5 h-4 w-4 shrink-0 text-primary" />
              <div>
                <p className="font-medium text-foreground">AI Score: Blinded</p>
                <p className="text-xs">
                  Your model&apos;s DR grade stays hidden until you submit your own grade for this
                  image.
                </p>
              </div>
            </div>
          )}

          <div className="space-y-4 rounded-xl border border-border bg-card p-4">
            <h2 className="text-base font-semibold text-foreground">Clinical DR Grading</h2>

            <fieldset className="space-y-1.5">
              <legend className="mb-1 text-xs font-medium text-muted-foreground">
                International DR Severity Scale
              </legend>
              {DR_GRADES.map((g) => (
                <label
                  key={g}
                  className={`flex cursor-pointer items-center justify-between rounded-lg border px-3 py-2 text-sm transition-colors ${
                    grade === g
                      ? "border-primary bg-primary/10 text-foreground"
                      : "border-border bg-background/40 text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <span className="flex items-center gap-2.5">
                    <input
                      type="radio"
                      name="dr-grade"
                      checked={grade === g}
                      onChange={() => handleGradeChange(g)}
                      className="accent-primary"
                    />
                    <span className="font-mono font-medium">{g}</span>
                    <span>{DR_LABELS[g]}</span>
                  </span>
                  {g >= 2 && <span className="text-[11px] text-muted-foreground">Referable</span>}
                </label>
              ))}
            </fieldset>

            <div className="space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-xs font-medium text-muted-foreground">
                  Observed lesions ({lesions.length}/{LESION_OPTIONS.length})
                </p>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setLesions([...LESION_OPTIONS])}
                    disabled={lesions.length === LESION_OPTIONS.length}
                    className="rounded border border-border bg-secondary/60 px-2 py-0.5 text-[11px] font-medium text-foreground transition-colors hover:bg-secondary disabled:opacity-40"
                  >
                    Select all
                  </button>
                  <button
                    type="button"
                    onClick={() => setLesions([])}
                    disabled={lesions.length === 0}
                    className="rounded border border-border bg-secondary/60 px-2 py-0.5 text-[11px] font-medium text-foreground transition-colors hover:bg-secondary disabled:opacity-40"
                  >
                    Deselect all
                  </button>
                </div>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {LESION_OPTIONS.map((item) => (
                  <label
                    key={item}
                    className="flex cursor-pointer items-center gap-2 rounded-md border border-border/70 bg-background/40 px-2.5 py-1.5 text-xs text-foreground"
                  >
                    <input
                      type="checkbox"
                      checked={lesions.includes(item)}
                      onChange={() => toggleLesion(item)}
                      className="accent-primary"
                    />
                    <span>{item}</span>
                  </label>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <label className="space-y-1 text-xs text-muted-foreground">
                <span>Image quality</span>
                <select
                  value={imageQuality}
                  onChange={(e) => setImageQuality(e.target.value as ImageQuality)}
                  className="w-full rounded-md border border-border bg-background px-2.5 py-1.5 text-sm text-foreground"
                >
                  <option value="good">Good</option>
                  <option value="adequate">Adequate</option>
                  <option value="ungradable">Ungradable</option>
                </select>
              </label>
              <label className="flex cursor-pointer items-center gap-2 self-end rounded-md border border-border bg-background/50 px-3 py-2 text-xs text-foreground">
                <input
                  type="checkbox"
                  checked={referable}
                  onChange={(e) => setReferable(e.target.checked)}
                  className="accent-primary"
                />
                <span>Referable DR (≥ 2)</span>
              </label>
            </div>

            <label className="block space-y-1 text-xs text-muted-foreground">
              <span>Clinical comment</span>
              <textarea
                rows={2}
                value={comment}
                onChange={(e) => setComment(e.target.value)}
                placeholder="Optional notes on macula, vessels, or image artefacts..."
                className="w-full rounded-md border border-border bg-background px-3 py-2 text-sm text-foreground placeholder:text-muted-foreground/70"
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
                className="flex-1 rounded-lg bg-primary px-4 py-2.5 text-sm font-semibold text-primary-foreground transition-opacity hover:opacity-90"
              >
                {existing ? "Update grade & comparison" : "Submit grade & reveal AI score"}
              </button>
            </div>
          </div>

          {existing && existing.modifications.length > 0 && (
            <div className="space-y-2.5 rounded-xl border border-border bg-card p-4">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-foreground">Saved Modifications</h3>
                <span className="font-mono text-xs text-muted-foreground">
                  {existing.modifications.length}{" "}
                  {existing.modifications.length === 1 ? "entry" : "entries"}
                </span>
              </div>
              <ol className="space-y-2">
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
                        <GradeChip grade={mod.grade} />
                      </div>
                      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-0.5 text-[11px] text-muted-foreground">
                        <span>{mod.clinicianName}</span>
                        <time dateTime={mod.timestamp} className="font-mono">
                          {formatAuditTimestamp(mod.timestamp)}
                        </time>
                      </div>
                    </li>
                  );
                })}
              </ol>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
