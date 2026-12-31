import { DR_LABELS, type DRGrade } from "@/lib/dr-data";

const GRADE_CLASS: Record<DRGrade, string> = {
  0: "bg-grade-0 text-grade-foreground",
  1: "bg-grade-1 text-grade-foreground",
  2: "bg-grade-2 text-grade-foreground",
  3: "bg-grade-3 text-grade-foreground",
  4: "bg-grade-4 text-grade-foreground",
};

export function GradeChip({ grade }: { grade: DRGrade }) {
  return (
    <span
      className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold ${GRADE_CLASS[grade]}`}
    >
      Grade {grade} · {DR_LABELS[grade]}
    </span>
  );
}

export function AgreementBadge({
  clinicianGrade,
  aiGrade,
}: {
  clinicianGrade: DRGrade;
  aiGrade: DRGrade;
}) {
  const diff = Math.abs(clinicianGrade - aiGrade);
  if (diff === 0) {
    return (
      <span className="inline-flex items-center rounded-full bg-grade-0 px-2.5 py-0.5 text-xs font-semibold text-grade-foreground">
        Exact match
      </span>
    );
  }
  if (diff === 1) {
    return (
      <span className="inline-flex items-center rounded-full bg-grade-2 px-2.5 py-0.5 text-xs font-semibold text-grade-foreground">
        Off by 1 grade
      </span>
    );
  }
  return (
    <span className="inline-flex items-center rounded-full bg-grade-4 px-2.5 py-0.5 text-xs font-semibold text-grade-foreground">
      Off by {diff} grades
    </span>
  );
}
