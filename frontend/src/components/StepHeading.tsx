import type { ReactNode } from "react";
import { Check } from "lucide-react";

/** The numbered badge of a workflow step: filled when current, a check when done. */
export function StepBadge({
  step,
  state = "todo",
}: {
  step: string;
  state?: "todo" | "current" | "done";
}) {
  return (
    <span
      aria-hidden="true"
      className={`flex h-6 min-w-6 shrink-0 items-center justify-center rounded-full px-1 font-mono text-xs font-bold ${
        state === "done"
          ? "bg-grade-0 text-grade-foreground"
          : state === "current"
            ? "bg-primary text-primary-foreground"
            : "bg-secondary text-secondary-foreground"
      }`}
    >
      {state === "done" ? <Check className="h-3.5 w-3.5" /> : step}
    </span>
  );
}

/** "3b · DR severity" with a one-line hint below. */
export function StepHeading({
  step,
  title,
  hint,
  state = "current",
  level = 2,
  action,
}: {
  step: string;
  title: string;
  hint?: ReactNode;
  state?: "todo" | "current" | "done";
  level?: 2 | 3;
  action?: ReactNode;
}) {
  const Heading = level === 2 ? "h2" : "h3";
  return (
    <div className="flex items-start gap-2.5">
      <StepBadge step={step} state={state} />
      <div className="min-w-0 flex-1">
        <Heading
          className={`${level === 2 ? "text-base" : "text-sm"} font-semibold text-foreground`}
        >
          <span className="sr-only">Step {step}: </span>
          {title}
        </Heading>
        {hint && <p className="text-xs text-muted-foreground">{hint}</p>}
      </div>
      {action}
    </div>
  );
}
