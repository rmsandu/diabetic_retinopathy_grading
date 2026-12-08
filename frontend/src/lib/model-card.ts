/**
 * Facts about the served model, generated from the evaluation outputs by
 * `scripts/build_model_card.py` (tests/test_model_card.py keeps the two in step). Used by the
 * model page and by the "?" explanations next to the AI result.
 */
import raw from "@/data/model-card.json";

export interface MetricValue {
  value: number;
  low: number | null;
  high: number | null;
}

export type MetricKey =
  | "qwk"
  | "referable_dr_auroc"
  | "macro_auroc"
  | "referable_dr_sensitivity"
  | "referable_dr_specificity"
  | "accuracy"
  | "balanced_accuracy"
  | "macro_f1"
  | "cohen_kappa";

export interface Cohort {
  label: string;
  n: number;
  ciUnit: string | null;
  metrics: Record<MetricKey, MetricValue>;
  ece: number | null;
  confusionMatrix: number[][];
  perClass: {
    grade: number;
    label: string;
    precision: number;
    recall: number;
    f1: number;
    support: number;
  }[];
}

export interface EpochRow {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  accuracy: number;
  balancedAccuracy: number;
  macroF1: number;
  qwk: number;
}

export interface ModelCard {
  run: string;
  training: {
    backbone: string;
    imageSize: number;
    epochs: number;
    epochsRun: number;
    selectedEpoch: number | null;
    selectionMetric: string;
    batchSize: number;
    gradAccum: number;
    learningRate: number;
    weightDecay: number;
    warmupRatio: number;
    loss: string;
    classWeights: string;
    augment: string;
    patience: number;
    seed: number;
    splitManifest: string;
  };
  calibration: {
    temperature: number;
    uncertaintyMaxProb: number;
    uncertaintyMargin: number;
    valEce: number;
  };
  data: {
    splitCounts: Record<"train" | "val" | "test", number[]>;
    patients: number;
    sourcePhotos: number;
    idridOverlap: number | null;
  };
  cohorts: { eam_test: Cohort; idrid_external: Cohort };
  curve: EpochRow[];
  servedIdrid: {
    modelVersion: string;
    n: number;
    refusedByQualityGate: number;
    referableAuc: number;
    roc: { fpr: number; tpr: number; threshold: number }[];
    operatingPoint: { sensitivity: number; specificity: number };
    reliability: { low: number; high: number; n: number; confidence: number; accuracy: number }[];
    ece10: number;
    accuracy: number;
  } | null;
}

export const MODEL_CARD = raw as unknown as ModelCard;

export const METRIC_LABELS: Record<MetricKey, { label: string; hint: string }> = {
  qwk: {
    label: "Quadratic weighted kappa",
    hint: "Agreement with the reference grade beyond chance; a 2-grade miss costs 4× a 1-grade miss. The standard DR-grading metric.",
  },
  referable_dr_auroc: {
    label: "Referable DR AUROC",
    hint: "How well P(grade ≥ 2) ranks referable above non-referable eyes, over all thresholds.",
  },
  macro_auroc: { label: "Macro AUROC", hint: "Mean over the 5 grades of the one-vs-rest AUROC." },
  referable_dr_sensitivity: {
    label: "Referable DR sensitivity",
    hint: "Share of eyes with grade ≥ 2 that the AI also calls grade ≥ 2.",
  },
  referable_dr_specificity: {
    label: "Referable DR specificity",
    hint: "Share of eyes with grade 0–1 that the AI also calls grade 0–1.",
  },
  accuracy: {
    label: "Accuracy",
    hint: "Share of exact grade matches. Dominated by the largest grade.",
  },
  balanced_accuracy: {
    label: "Balanced accuracy",
    hint: "Mean recall over the 5 grades; chance = 0.20.",
  },
  macro_f1: {
    label: "Macro F1",
    hint: "Mean over grades of the harmonic mean of precision and recall.",
  },
  cohen_kappa: {
    label: "Cohen's kappa",
    hint: "Agreement beyond chance; every disagreement counts the same.",
  },
};

/** "clean_v1_A_ce_512@9baa4e3ef565" -> { run, hash } */
export function splitModelVersion(version: string): { run: string; hash: string | null } {
  const at = version.lastIndexOf("@");
  return at < 0
    ? { run: version, hash: null }
    : { run: version.slice(0, at), hash: version.slice(at + 1) };
}

export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`;
export const num = (x: number, digits = 3) => x.toFixed(digits);
