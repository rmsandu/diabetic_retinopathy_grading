import { createFileRoute, Link } from "@tanstack/react-router";
import { ArrowLeft, TriangleAlert } from "lucide-react";
import type { ReactNode } from "react";
import { ConfusionMatrixChart } from "@/components/charts/ConfusionMatrixChart";
import { EpochLineChart } from "@/components/charts/EpochLineChart";
import { MetricsCiChart } from "@/components/charts/MetricsCiChart";
import { ReliabilityChart } from "@/components/charts/ReliabilityChart";
import { RocChart } from "@/components/charts/RocChart";
import { DataTable, SERIES, fmt } from "@/components/charts/chart-kit";
import { DR_LABELS, type DRGrade } from "@/lib/dr-data";
import { useServingModelVersion } from "@/lib/use-serving-model";
import {
  METRIC_LABELS,
  MODEL_CARD,
  pct,
  splitModelVersion,
  type MetricKey,
} from "@/lib/model-card";

export const Route = createFileRoute("/model")({
  head: () => ({
    meta: [
      { title: "The AI model — how it was trained and how well it grades DR" },
      {
        name: "description",
        content:
          "SwinV2-Tiny diabetic retinopathy grader: training data, method, and results on EAM test and the external IDRiD set, with confidence intervals.",
      },
      { property: "og:title", content: "The AI model behind the DR grading workbench" },
      {
        property: "og:description",
        content:
          "Training data, method and results (QWK, AUROC, sensitivity, specificity) with 95% CIs.",
      },
      { property: "og:type", content: "article" },
      { name: "twitter:card", content: "summary" },
    ],
  }),
  component: ModelPage,
});

const CHART_METRICS: MetricKey[] = [
  "qwk",
  "referable_dr_auroc",
  "macro_auroc",
  "referable_dr_sensitivity",
  "referable_dr_specificity",
  "accuracy",
  "balanced_accuracy",
  "macro_f1",
  "cohen_kappa",
];

function Section({
  id,
  n,
  title,
  children,
}: {
  id: string;
  n: number;
  title: string;
  children: ReactNode;
}) {
  return (
    <section id={id} className="scroll-mt-4 space-y-3">
      <h2 className="flex items-center gap-2.5 text-xl font-bold tracking-tight text-foreground">
        <span className="flex h-7 w-7 items-center justify-center rounded-full bg-primary font-mono text-sm text-primary-foreground">
          {n}
        </span>
        {title}
      </h2>
      {children}
    </section>
  );
}

function StatTile({ label, value, sub }: { label: string; value: string; sub: string }) {
  return (
    <div className="rounded-xl border border-border bg-card p-4">
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="mt-1 text-3xl font-semibold text-foreground">{value}</p>
      <p className="mt-0.5 text-xs text-muted-foreground">{sub}</p>
    </div>
  );
}

function ModelPage() {
  const card = MODEL_CARD;
  const { eam_test: eam, idrid_external: idrid } = card.cohorts;
  const t = card.training;
  const served = card.servedIdrid;
  const liveVersion = useServingModelVersion();
  const liveRun = liveVersion ? splitModelVersion(liveVersion).run : null;
  const ci = (m: MetricKey, c = idrid) =>
    `95% CI ${fmt(c.metrics[m].low)}–${fmt(c.metrics[m].high)}`;
  const split = card.data.splitCounts;
  const total = (xs: number[]) => xs.reduce((a, b) => a + b, 0);

  return (
    <main className="min-w-0 px-4 py-6 sm:px-6 lg:px-8">
      <article className="mx-auto max-w-5xl space-y-10">
        <header className="space-y-3">
          <Link
            to="/workbench"
            className="inline-flex items-center gap-1.5 text-sm text-primary hover:underline"
          >
            <ArrowLeft className="h-4 w-4" aria-hidden="true" /> Back to grading
          </Link>
          <p className="text-[11px] font-medium uppercase tracking-wider text-primary">
            Model card
          </p>
          <h1 className="text-3xl font-bold tracking-tight text-foreground">
            The AI grader: SwinV2-Tiny, fine-tuned for diabetic retinopathy
          </h1>
          <p className="max-w-3xl text-sm text-muted-foreground">
            The model reads one colour fundus photograph and returns a probability for each of the
            five ICDR grades. It was trained on about 71,000 photos from EyePACS, APTOS 2019 and
            Messidor and tested on photos it never saw, including the IDRiD set used in this
            workbench.
          </p>
          <p className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            Run{" "}
            <code className="rounded bg-secondary px-1.5 py-0.5 font-mono text-foreground">
              {card.run}
            </code>
            {served && (
              <>
                · weights{" "}
                <code className="rounded bg-secondary px-1.5 py-0.5 font-mono text-foreground">
                  @{splitModelVersion(served.modelVersion).hash}
                </code>
              </>
            )}
            {liveVersion && (
              <>
                · server runs{" "}
                <code className="rounded bg-secondary px-1.5 py-0.5 font-mono text-foreground">
                  {liveVersion}
                </code>
              </>
            )}
          </p>
          {liveRun && liveRun !== card.run && (
            <p
              role="alert"
              className="flex items-center gap-2 rounded-lg border border-grade-2/60 bg-grade-2/10 p-3 text-sm text-foreground"
            >
              <TriangleAlert className="h-4 w-4 text-grade-2" aria-hidden="true" />
              This page describes {card.run}, but the server runs {liveVersion}.
            </p>
          )}
        </header>

        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <StatTile
            label="IDRiD · quadratic weighted kappa"
            value={fmt(idrid.metrics.qwk.value, 2)}
            sub={ci("qwk")}
          />
          <StatTile
            label="IDRiD · referable DR AUROC"
            value={fmt(idrid.metrics.referable_dr_auroc.value, 2)}
            sub={ci("referable_dr_auroc")}
          />
          <StatTile
            label="IDRiD · referable sensitivity"
            value={pct(idrid.metrics.referable_dr_sensitivity.value, 0)}
            sub={ci("referable_dr_sensitivity")}
          />
          <StatTile
            label="IDRiD · referable specificity"
            value={pct(idrid.metrics.referable_dr_specificity.value, 0)}
            sub={ci("referable_dr_specificity")}
          />
        </div>

        <Section id="use" n={1} title="What it does and what it is for">
          <ul className="list-disc space-y-1 pl-5 text-sm text-muted-foreground">
            <li>
              <strong className="text-foreground">Input:</strong> one colour fundus photograph,
              resized to {t.imageSize} × {t.imageSize} px. A quality gate first refuses black or
              extremely noisy frames.
            </li>
            <li>
              <strong className="text-foreground">Output:</strong> P(grade 0…4) on the ICDR scale.
              The AI grade is the most probable grade; confidence is its probability; P(referable) =
              P(2) + P(3) + P(4).
            </li>
            <li>
              <strong className="text-foreground">Use here:</strong> a second opinion shown only
              after the clinician has saved their own grade (blinded comparison), for research and
              teaching.
            </li>
            <li>
              <strong className="text-foreground">Not for:</strong> diagnosis or referral decisions
              without a clinician. It is not a certified medical device and has not been validated
              prospectively.
            </li>
          </ul>
        </Section>

        <Section id="training" n={2} title="Architecture and training">
          <div className="grid gap-4 md:grid-cols-2 [&>*]:min-w-0">
            <div className="space-y-2 text-sm text-muted-foreground">
              <p>
                <strong className="text-foreground">Swin Transformer V2, Tiny</strong> (28 M
                parameters): a vision transformer that attends within shifted local windows, so it
                scales to high-resolution images. Start: the ImageNet-1k checkpoint{" "}
                <code className="font-mono text-foreground">{t.backbone}</code> (pretrained at 256
                px), with a new 5-grade head, fine-tuned end to end at {t.imageSize} px.
              </p>
              <p>
                Selection rule fixed before training: keep the epoch with the best{" "}
                {t.selectionMetric}. {t.epochsRun} of {t.epochs} planned epochs ran; epoch{" "}
                {t.selectedEpoch} is the served checkpoint. Training at 512 instead of 256 px
                improved every EAM test metric; class-weighted loss, focal loss and 30 epochs were
                tried and not selected by the same rule.
              </p>
            </div>
            <DataTable
              head={["Setting", "Value"]}
              rows={[
                ["Input size", `${t.imageSize} × ${t.imageSize} px`],
                ["Loss", t.loss === "ce" ? "Cross-entropy, no class weights" : t.loss],
                ["Optimiser", `AdamW, lr ${t.learningRate}, weight decay ${t.weightDecay}`],
                ["Schedule", `${pct(t.warmupRatio, 0)} warm-up, then cosine decay`],
                [
                  "Batch",
                  `${t.batchSize} × ${t.gradAccum} accumulation = ${t.batchSize * t.gradAccum}`,
                ],
                [
                  "Augmentation",
                  `${t.augment}: horizontal flip, ±15° rotation, mild colour jitter`,
                ],
                ["Early stopping", `patience ${t.patience} epochs on ${t.selectionMetric}`],
                [
                  "Calibration",
                  `temperature T = ${card.calibration.temperature.toFixed(3)} on validation`,
                ],
                ["Seed", String(t.seed)],
              ]}
            />
          </div>
        </Section>

        <Section id="data" n={3} title="Training and test data">
          <p className="text-sm text-muted-foreground">
            EAM combines EyePACS, APTOS 2019 and Messidor ({card.data.sourcePhotos.toLocaleString()}{" "}
            source photos, {card.data.patients.toLocaleString()} patients). We kept one un-augmented
            image per photo and split by patient, so both eyes of a person are always in the same
            split ({t.splitManifest}). IDRiD is an external test set (India, a different camera and
            population); no IDRiD photo is in EAM (near-duplicate search:{" "}
            {card.data.idridOverlap ?? 0} matches).
          </p>
          <DataTable
            head={[
              "Set",
              "Photos",
              ...([0, 1, 2, 3, 4] as DRGrade[]).map((g) => `${g} ${DR_LABELS[g]}`),
            ]}
            rows={[
              [
                "EAM train",
                total(split.train).toLocaleString(),
                ...split.train.map((v) => v.toLocaleString()),
              ],
              [
                "EAM validation",
                total(split.val).toLocaleString(),
                ...split.val.map((v) => v.toLocaleString()),
              ],
              [
                "EAM test",
                total(split.test).toLocaleString(),
                ...split.test.map((v) => v.toLocaleString()),
              ],
              [
                "IDRiD (external)",
                idrid.n.toLocaleString(),
                ...idrid.perClass.map((p) => p.support.toLocaleString()),
              ],
            ]}
          />
          <p className="text-xs text-muted-foreground">
            The grades are very unbalanced: in EAM, No DR outnumbers Severe NPDR about 60 to 1.
            IDRiD has far more advanced disease, so it is a harder and more clinically relevant
            test.
          </p>
        </Section>

        <Section id="results" n={4} title="Results">
          <MetricsCiChart metrics={CHART_METRICS} eam={eam} idrid={idrid} />
          {served && (
            <div className="grid gap-4 lg:grid-cols-2">
              <RocChart
                roc={served.roc}
                auc={served.referableAuc}
                aucCi={idrid.metrics.referable_dr_auroc}
                operatingPoint={served.operatingPoint}
                n={served.n}
                modelVersion={served.modelVersion}
              />
              <div id="calibration" className="scroll-mt-4">
                <ReliabilityChart
                  bins={served.reliability}
                  ece={served.ece10}
                  n={served.n}
                  eamEce={eam.ece}
                />
              </div>
            </div>
          )}
          <ConfusionMatrixChart cohorts={[eam, idrid]} />
          <div className="grid gap-4 lg:grid-cols-2">
            <EpochLineChart
              id="curve-qwk"
              title="Validation QWK by epoch"
              subtitle="EAM validation set; the checkpoint with the highest QWK is served."
              rows={card.curve}
              series={[{ key: "qwk", label: "Validation QWK", color: SERIES.eam }]}
              domain={[0.5, 0.9]}
              step={0.1}
              selectedEpoch={t.selectedEpoch}
            />
            <EpochLineChart
              id="curve-loss"
              title="Loss by epoch"
              subtitle="Cross-entropy. Validation loss stops falling after the selected epoch while training loss keeps dropping."
              rows={card.curve}
              series={[
                { key: "trainLoss", label: "Training loss", color: SERIES.train },
                { key: "valLoss", label: "Validation loss", color: SERIES.eam },
              ]}
              domain={[0.25, 0.65]}
              step={0.1}
              selectedEpoch={t.selectedEpoch}
            />
          </div>
          <figure className="space-y-2 rounded-xl border border-border bg-card p-4">
            <figcaption className="text-base font-semibold text-foreground">
              Per-grade recall and precision
            </figcaption>
            <DataTable
              head={[
                "Grade",
                "EAM recall",
                "EAM precision",
                "IDRiD recall",
                "IDRiD precision",
                "IDRiD photos",
              ]}
              rows={eam.perClass.map((p, i) => [
                `${p.grade} ${p.label}`,
                fmt(p.recall, 2),
                fmt(p.precision, 2),
                fmt(idrid.perClass[i]!.recall, 2),
                fmt(idrid.perClass[i]!.precision, 2),
                idrid.perClass[i]!.support,
              ])}
            />
          </figure>
          <div className="rounded-xl border border-border bg-card p-4 text-sm text-muted-foreground">
            <p className="mb-1 font-semibold text-foreground">How to read the metrics</p>
            <dl className="grid gap-x-6 gap-y-1 sm:grid-cols-2">
              {CHART_METRICS.map((m) => (
                <div key={m}>
                  <dt className="inline font-medium text-foreground">{METRIC_LABELS[m].label}: </dt>
                  <dd className="inline">{METRIC_LABELS[m].hint}</dd>
                </div>
              ))}
            </dl>
          </div>
        </Section>

        <Section id="confidence" n={5} title="Confidence and calibration">
          <ul className="list-disc space-y-1 pl-5 text-sm text-muted-foreground">
            <li>
              Probabilities = softmax(logits / T) with T = {card.calibration.temperature.toFixed(3)}
              , fitted on the EAM validation set (validation ECE {fmt(card.calibration.valEce)}).
            </li>
            <li>
              A score is flagged <em>uncertain</em> when the top probability is below{" "}
              {pct(card.calibration.uncertaintyMaxProb, 0)} or less than{" "}
              {pct(card.calibration.uncertaintyMargin, 0)} points above the second most likely
              grade.
            </li>
            <li>
              Expected calibration error: EAM test {fmt(eam.ece)}, IDRiD {fmt(idrid.ece)}. On IDRiD
              the model is over-confident: treat confidence as a ranking signal, not an exact
              probability.
            </li>
          </ul>
        </Section>

        <Section id="limits" n={6} title="Known limitations">
          <ul className="list-disc space-y-1 pl-5 text-sm text-muted-foreground">
            <li>
              Mild NPDR is hard: recall {fmt(eam.perClass[1]!.recall, 2)} on EAM test (most are
              called No DR) and {fmt(idrid.perClass[1]!.recall, 2)} on IDRiD's{" "}
              {idrid.perClass[1]!.support} mild photos.
            </li>
            <li>
              Severe NPDR and PDR are often graded one or two steps too low (IDRiD recall{" "}
              {fmt(idrid.perClass[3]!.recall, 2)} and {fmt(idrid.perClass[4]!.recall, 2)}); the
              referral decision (grade ≥ 2) is much more reliable than the exact grade.
            </li>
            <li>
              The provided EAM split leaked patients and contained grade-specific offline
              augmentations that the model can learn as a shortcut; this model uses the clean,
              patient-grouped re-split instead, which is why its balanced accuracy is lower than the
              published benchmark's.
            </li>
            <li>
              Photos the quality gate refuses get no AI grade; poor-quality photos are graded with a
              warning. Diabetic macular oedema is not assessed.
            </li>
          </ul>
        </Section>
      </article>
    </main>
  );
}
