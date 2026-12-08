import { Link } from "@tanstack/react-router";
import { BookOpen } from "lucide-react";
import { CITATIONS } from "@/lib/citations";
import { useServingModelVersion } from "@/lib/use-serving-model";

/** On every page: where the photos, the training data and the model come from. */
export function SiteFooter() {
  const modelVersion = useServingModelVersion();

  return (
    <footer className="border-t border-border bg-sidebar px-4 py-6 text-xs text-muted-foreground sm:px-6 lg:px-8">
      <div className="mx-auto max-w-6xl space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="font-semibold uppercase tracking-wider text-sidebar-foreground">
            Sources and citations
          </p>
          <Link
            to="/model"
            className="inline-flex items-center gap-1.5 rounded-md border border-primary/40 bg-primary/10 px-3 py-1.5 font-medium text-primary hover:bg-primary/20"
          >
            <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
            How the AI model was trained and evaluated
          </Link>
        </div>
        <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {CITATIONS.map((c) => (
            <li key={c.id} className="min-w-0 space-y-0.5 break-words">
              <p className="font-medium text-sidebar-foreground">{c.role}</p>
              <p>{c.text}</p>
              <p className="flex flex-wrap gap-x-3 gap-y-0.5">
                {c.links.map((l) => (
                  <a
                    key={l.href}
                    href={l.href}
                    target="_blank"
                    rel="noreferrer"
                    className="text-primary underline-offset-2 hover:underline"
                  >
                    {l.label}
                  </a>
                ))}
              </p>
            </li>
          ))}
        </ul>
        <p className="border-t border-border pt-3">
          Research comparison aid only — not a validated clinical diagnostic device.
          {modelVersion && (
            <>
              {" "}
              Model in use:{" "}
              <span className="font-mono text-sidebar-foreground">{modelVersion}</span>.
            </>
          )}
        </p>
      </div>
    </footer>
  );
}
