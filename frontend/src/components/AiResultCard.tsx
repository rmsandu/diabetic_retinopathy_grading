import type { ReactNode } from "react";
import {
  BadgeCheck,
  CircleCheck,
  EyeOff,
  ImageOff,
  ShieldCheck,
  TriangleAlert,
} from "lucide-react";
import { AgreementBadge, GradeChip } from "@/components/GradeChip";
import { HelpTip } from "@/components/HelpTip";
import { StepHeading } from "@/components/StepHeading";
import {
  hasAiGrade,
  isReferable,
  type AiScoreRecord,
  type ClinicianGradeRecord,
  type ReferenceGrade,
} from "@/lib/dr-data";
import { MODEL_CARD, pct, splitModelVersion } from "@/lib/model-card";
import { appPath } from "@/lib/paths";

const { calibration, cohorts } = MODEL_CARD;

/** What "confidence" means, with the numbers the server really uses. */
export function ConfidenceHelp() {
  return (
    <span className="block space-y-2">
      <span className="block font-semibold text-foreground">How confidence is computed</span>
      <span className="block">
        The network outputs one score per ICDR grade (0–4). The scores are divided by a temperature
        T = {calibration.temperature.toFixed(3)} (fitted on the EAM validation set so that the
        probabilities are calibrated) and turned into probabilities with a softmax; the five add up
        to 100%.
      </span>
      <span className="block">
        <strong className="text-foreground">AI grade</strong> = the most probable grade.{" "}
        <strong className="text-foreground">Confidence</strong> = that grade&apos;s probability.{" "}
        <strong className="text-foreground">P(referable)</strong> = P(2) + P(3) + P(4).
      </span>
      <span className="block">
        Flagged <em>uncertain</em> when confidence is below {pct(calibration.uncertaintyMaxProb, 0)}{" "}
        or less than {pct(calibration.uncertaintyMargin, 0)} points above the runner-up grade.
      </span>
      <span className="block text-muted-foreground">
        Calibration error (ECE) is {cohorts.eam_test.ece?.toFixed(3)} on EAM test but{" "}
        {cohorts.idrid_external.ece?.toFixed(3)} on IDRiD: on these photos read confidence as a
        relative signal, not an exact probability.
      </span>
      <a
        href={appPath("/model#calibration")}
        target="_blank"
        rel="noopener"
        className="block font-medium text-primary hover:underline"
      >
        Calibration details →
      </a>
    </span>
  );
}

/** What the model version string means. */
export function ModelHelp({ version }: { version: string }) {
  const { run, hash } = splitModelVersion(version);
  return (
    <span className="block space-y-2">
      <span className="block font-semibold text-foreground">Which model scored this photo</span>
      <span className="block">
        <code className="font-mono text-foreground">{run}</code> is the training run:{" "}
        {run === MODEL_CARD.run
          ? `SwinV2-Tiny fine-tuned at ${MODEL_CARD.training.imageSize} px on the patient-grouped EAM split (clean v1), run A, unweighted cross-entropy.`
          : "see the model page for the run this server documents."}
      </span>
      {hash && (
        <span className="block">
          <code className="font-mono text-foreground">@{hash}</code> is the start of the SHA-256
          hash of the weights file, so every AI score traces back to the exact weights.
        </span>
      )}
      <a
        href={appPath("/model")}
        target="_blank"
        rel="noopener"
        className="block font-medium text-primary hover:underline"
      >
        How this model was trained and evaluated →
      </a>
    </span>
  );
}

function Tile({ label, help, children }: { label: string; help?: ReactNode; children: ReactNode }) {
  return (
    <div className="min-w-0 rounded-lg border border-border bg-background/50 p-3">
      <div className="flex items-center justify-between gap-1">
        <p className="text-xs font-medium text-muted-foreground">{label}</p>
        {help}
      </div>
      <div className="mt-1">{children}</div>
    </div>
  );
}

interface AiResultCardProps {
  existing: ClinicianGradeRecord | undefined;
  revealedAi: AiScoreRecord | null | undefined;
  /** Public demo: the IDRiD experts' grade, revealed together with the AI score. */
  reference?: ReferenceGrade | null;
}

const DME_RISK: Record<number, string> = { 0: "none", 1: "low", 2: "high" };

/** The dataset's own grade for the photo, so a demo visitor can check themselves and the AI. */
function ReferenceRow({ reference }: { reference: ReferenceGrade }) {
  return (
    <div
      data-testid="reference-grade"
      className="flex flex-wrap items-center gap-2 rounded-lg border border-border bg-background/50 px-3 py-2 text-xs"
    >
      <span className="inline-flex items-center gap-1 font-medium text-muted-foreground">
        <BadgeCheck className="h-3.5 w-3.5 text-primary" aria-hidden="true" /> IDRiD reference grade
      </span>
      <GradeChip grade={reference.drGrade} />
      {reference.dmeRisk != null && (
        <span className="text-muted-foreground">
          Macular oedema risk: {DME_RISK[reference.dmeRisk] ?? reference.dmeRisk}
        </span>
      )}
      <HelpTip label="What is the reference grade?" align="end">
        <span className="block">
          The grade the IDRiD experts gave this photo (Porwal et al., 2018). The public demo shows
          it once you have saved your own grade, so you can compare yourself and the AI with it.
        </span>
      </HelpTip>
    </div>
  );
}

/** Step 4: the AI result, shown only after the clinician saved a grade (blinding). */
export function AiResultCard({ existing, revealedAi, reference }: AiResultCardProps) {
  if (!existing || !revealedAi) {
    return (
      <div
        id="ai-result"
        className="scroll-mt-4 space-y-2 rounded-xl border border-dashed border-border bg-card/60 p-4"
      >
        <StepHeading
          step="4"
          title="Compare with AI"
          state="todo"
          hint="Unlocks after you submit your grade."
        />
        <p className="flex items-start gap-2 text-xs text-muted-foreground">
          <EyeOff className="mt-0.5 h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
          <span>
            <span className="font-medium text-foreground">AI score: blinded. </span>
            {existing
              ? "This photo has no AI score yet: run the AI scoring under step 5 (Review agreement)."
              : "The AI grade stays hidden until you submit your own grade for this photo."}
          </span>
        </p>
      </div>
    );
  }

  const graded = hasAiGrade(revealedAi);
  const aiReferable = graded ? isReferable(revealedAi.grade) : null;

  return (
    <section
      id="ai-result"
      aria-label="AI result"
      className="scroll-mt-4 space-y-3 rounded-xl border-2 border-primary/50 bg-card p-4"
    >
      <StepHeading
        step="4"
        title="Compare with AI"
        hint="Your grade is saved; here is the model's result for this photo."
        action={
          existing.imageQuality !== "ungradable" && graded ? (
            <AgreementBadge clinicianGrade={existing.grade} aiGrade={revealedAi.grade} />
          ) : undefined
        }
      />

      <div className="grid gap-2 text-xs sm:grid-cols-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-medium text-muted-foreground">Your grade</span>
          {existing.imageQuality === "ungradable" ? (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-grade-2 px-2.5 py-0.5 font-semibold text-grade-foreground">
              <ImageOff className="h-3.5 w-3.5" aria-hidden="true" /> Ungradable · no DR grade
            </span>
          ) : (
            <GradeChip grade={existing.grade} />
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1 font-medium text-muted-foreground">
            <ShieldCheck className="h-3.5 w-3.5 text-primary" aria-hidden="true" /> AI grade
          </span>
          {graded ? (
            <GradeChip grade={revealedAi.grade} />
          ) : (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-grade-2 px-2.5 py-0.5 font-semibold text-grade-foreground">
              <ImageOff className="h-3.5 w-3.5" aria-hidden="true" /> Ungradable · no AI grade
            </span>
          )}
        </div>
      </div>

      {reference && <ReferenceRow reference={reference} />}

      {graded ? (
        <div className="grid grid-cols-2 gap-2">
          <Tile
            label="AI confidence"
            help={
              <HelpTip label="How is confidence computed?" align="end">
                <ConfidenceHelp />
              </HelpTip>
            }
          >
            <p className="text-3xl font-semibold text-foreground" data-testid="ai-confidence">
              {pct(revealedAi.confidence)}
            </p>
            {revealedAi.uncertain && (
              <p className="mt-1 inline-flex items-center gap-1 text-xs font-medium text-grade-2">
                <TriangleAlert className="h-3.5 w-3.5" aria-hidden="true" /> Uncertain
              </p>
            )}
          </Tile>
          <Tile
            label="AI referable DR"
            help={
              <HelpTip label="What does AI referable mean?" align="end">
                <span className="block space-y-2">
                  <span className="block">
                    <strong className="text-foreground">Referable</strong> = AI grade 2 or higher
                    (moderate NPDR or worse), the usual referral threshold.
                  </span>
                  <span className="block">
                    P(referable) adds the probabilities of grades 2–4, so it can be high even when
                    the single most likely grade is below 2.
                  </span>
                </span>
              </HelpTip>
            }
          >
            <p className="inline-flex items-center gap-1.5 text-2xl font-semibold text-foreground">
              {aiReferable ? (
                <TriangleAlert className="h-6 w-6 text-grade-3" aria-hidden="true" />
              ) : (
                <CircleCheck className="h-6 w-6 text-grade-0" aria-hidden="true" />
              )}
              {aiReferable ? "Yes" : "No"}
            </p>
            {revealedAi.pReferable != null && (
              <p className="mt-1 text-xs text-muted-foreground">
                P(referable) {pct(revealedAi.pReferable)}
              </p>
            )}
          </Tile>
        </div>
      ) : (
        <p className="text-xs text-muted-foreground">
          The quality gate refused this photo, so the model did not grade it.
        </p>
      )}

      <div className="flex flex-wrap items-center gap-2 rounded-lg border border-border bg-background/50 px-3 py-2 text-xs">
        <span className="font-medium text-muted-foreground">Model</span>
        <a
          href={appPath("/model")}
          target="_blank"
          rel="noopener"
          className="min-w-0 truncate rounded-md bg-secondary px-2 py-0.5 font-mono text-foreground hover:bg-secondary/70 hover:underline"
          title="How this model was trained and evaluated (opens in a new tab)"
        >
          {revealedAi.modelVersion}
        </a>
        <HelpTip label="What does the model version mean?" align="end">
          <ModelHelp version={revealedAi.modelVersion} />
        </HelpTip>
      </div>

      {revealedAi.qualityReason && (
        <p
          role="note"
          className="flex items-start gap-1.5 rounded-md border border-grade-2/40 bg-grade-2/10 px-2.5 py-1.5 text-xs text-foreground"
        >
          <TriangleAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-grade-2" aria-hidden="true" />
          <span>{revealedAi.qualityReason}</span>
        </p>
      )}
      <p className="text-[11px] text-muted-foreground">
        Research comparison aid only — not a validated clinical diagnostic device.
      </p>
    </section>
  );
}
