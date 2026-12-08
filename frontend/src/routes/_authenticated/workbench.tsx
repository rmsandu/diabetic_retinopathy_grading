import { createFileRoute, useNavigate } from "@tanstack/react-router";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AdminPanel } from "@/components/AdminPanel";
import { ScoreCard } from "@/components/ScoreCard";
import { signOut } from "@/lib/api-client";
import { fetchWorkbench, saveGradeRecord, saveProfile } from "@/lib/workbench-data";
import { useEffect, useMemo, useState } from "react";
import { BarChart3, Eye, Microscope, Search } from "lucide-react";
import { DashboardView } from "@/components/DashboardView";
import { FundusGradeView } from "@/components/FundusGradeView";
import { GradeChip } from "@/components/GradeChip";
import {
  DR_GRADES,
  DR_SHORT_LABELS,
  formatAuditTimestamp,
  getAiScoreIfUnblinded,
  hasAiGrade,
  setLoadedAiScores,
  type FundusCase,
  type ClinicianGradeRecord,
  type DRGrade,
} from "@/lib/dr-data";

export const Route = createFileRoute("/_authenticated/workbench")({
  head: () => ({
    meta: [
      { title: "AI Assisted Workflow for Retina Diseases — IDRiD Blinded Grading" },
      {
        name: "description",
        content:
          "Clinical preview for an IDRiD diabetic retinopathy grading workbench, currently using synthetic sample cases with a fundus viewer and blinded AI comparison.",
      },
      { property: "og:title", content: "AI Assisted Workflow for Retina Diseases — IDRiD Clinical Preview" },
      {
        property: "og:description",
        content:
          "IDRiD clinical grading preview with synthetic sample cases, DR severity assessment, and blinded sample AI scores.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: WorkbenchPreview,
});

type TabView = "cases" | "grade" | "dashboard";
const EMPTY_CASES: FundusCase[] = [];

function WorkbenchPreview() {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const { data, error: loadError } = useQuery({ queryKey: ["workbench"], queryFn: fetchWorkbench });
  if (data) setLoadedAiScores(data.aiScores, data.aiUngradable);
  const ALL_CASES = data?.cases ?? EMPTY_CASES;
  const [saveError, setSaveError] = useState("");
  const [activeTab, setActiveTab] = useState<TabView>("cases");
  const [clinicianName, setClinicianName] = useState("");
  const [doctorId, setDoctorId] = useState("");
  const [gradesByImage, setGradesByImage] = useState<Record<string, ClinicianGradeRecord>>({});
  const [selectedId, setSelectedId] = useState<string>("");

  // Sidebar filters
  const [eyeFilter, setEyeFilter] = useState<"all" | "left" | "right">("all");
  const [minAge, setMinAge] = useState(0);
  const [maxAge, setMaxAge] = useState(120);
  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState<"all" | "not_graded" | "graded">("all");
  const [clinGradeFilter, setClinGradeFilter] = useState<DRGrade | "all">("all");
  const [aiGradeFilter, setAiGradeFilter] = useState<DRGrade | "all">("all");
  const [agreementFilter, setAgreementFilter] = useState<"all" | "agree" | "disagree">("all");

  useEffect(() => {
    if (!data) return;
    setGradesByImage(data.grades);
    setClinicianName((prev) => prev || data.fullName);
    setDoctorId((prev) => prev || data.doctorId);
    setSelectedId((prev) => prev || data.cases[0]?.imageId || "");
  }, [data]);

  const persistProfile = () => {
    if (!data) return;
    saveProfile(data.userId, clinicianName, doctorId).catch(() => setSaveError("Couldn't save your profile."));
  };

  const handleClinicianChange = (name: string) => setClinicianName(name);
  const handleDoctorIdChange = (id: string) => setDoctorId(id);

  const handleSaveGrade = (record: ClinicianGradeRecord) => {
    if (!data) return;
    setGradesByImage((prev) => ({ ...prev, [record.imageId]: record }));
    setSaveError("");
    saveGradeRecord(data.userId, record)
      .then(() => {
        persistProfile();
        return queryClient.invalidateQueries({ queryKey: ["workbench"] });
      })
      .catch(() => setSaveError("This grade was not saved. Check your connection and try again."));
  };

  const handleSignOut = async () => {
    await queryClient.cancelQueries();
    queryClient.clear();
    signOut();
    void navigate({ to: "/auth", replace: true });
  };

  const filteredCases = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return ALL_CASES.filter((c) => {
      const clin = gradesByImage[c.imageId];
      const ai = getAiScoreIfUnblinded(c.imageId, clin);
      if (eyeFilter !== "all" && c.eye !== eyeFilter) return false;
      if (c.age !== null && (c.age < minAge || c.age > maxAge)) return false;
      if (q && !c.patientId.toLowerCase().includes(q) && !c.imageId.toLowerCase().includes(q))
        return false;
      if (statusFilter === "graded" && !clin) return false;
      if (statusFilter === "not_graded" && clin) return false;
      if (
        clinGradeFilter !== "all" &&
        (!clin || clin.imageQuality === "ungradable" || clin.grade !== clinGradeFilter)
      )
        return false;
      // AI filters strictly apply only after clinician has graded the image
      if (
        aiGradeFilter !== "all" &&
        (!clin || clin.imageQuality === "ungradable" || !hasAiGrade(ai) || ai.grade !== aiGradeFilter)
      )
        return false;
      if (
        agreementFilter === "agree" &&
        (!clin || clin.imageQuality === "ungradable" || !hasAiGrade(ai) || clin.grade !== ai.grade)
      )
        return false;
      if (
        agreementFilter === "disagree" &&
        (!clin || clin.imageQuality === "ungradable" || !hasAiGrade(ai) || clin.grade === ai.grade)
      )
        return false;
      return true;
    });
  }, [
    eyeFilter,
    minAge,
    maxAge,
    searchQuery,
    statusFilter,
    clinGradeFilter,
    aiGradeFilter,
    agreementFilter,
    gradesByImage,
    ALL_CASES,
    data,
  ]);

  const openCase = (imageId: string) => {
    setSelectedId(imageId);
    setActiveTab("grade");
  };

  const gradedCount = filteredCases.filter((c) => Boolean(gradesByImage[c.imageId])).length;
  const nextUngraded = filteredCases.find((c) => !gradesByImage[c.imageId]);

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground lg:flex-row">
      <aside className="w-full shrink-0 border-b border-sidebar-border bg-sidebar p-4 lg:w-72 lg:border-b-0 lg:border-r">
        <div className="mb-4">
          <p className="text-[11px] font-medium uppercase tracking-wider text-primary">
            IDRiD · Blinded grading
          </p>
          <h1 className="text-lg font-bold tracking-tight text-sidebar-foreground">
            AI Assisted Workflow for Retina Diseases
          </h1>
          <p className="mt-2 text-xs text-muted-foreground">
            Test dataset: IDRiD
          </p>
          <p className="mt-1 text-xs text-muted-foreground">
            {ALL_CASES.length} cases · sample cases are synthetic
          </p>
          <button type="button" onClick={() => void handleSignOut()} className="mt-2 text-xs text-primary underline">
            Sign out
          </button>
        </div>

        <nav className="mb-5 grid grid-cols-3 gap-1.5 lg:grid-cols-1" aria-label="Workbench pages">
          {[
            { id: "cases" as const, label: "Cases", icon: Eye },
            { id: "grade" as const, label: "Grade", icon: Microscope },
            { id: "dashboard" as const, label: "Dashboard", icon: BarChart3 },
          ].map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`flex items-center justify-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition-colors lg:justify-start ${
                  active
                    ? "bg-sidebar-accent text-sidebar-accent-foreground ring-1 ring-primary/40"
                    : "text-muted-foreground hover:bg-sidebar-accent/60 hover:text-sidebar-foreground"
                }`}
              >
                <Icon className="h-4 w-4 text-primary" />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="space-y-4 border-t border-sidebar-border pt-4">
          <label className="block space-y-1 text-xs text-muted-foreground">
            <span className="font-semibold text-sidebar-foreground">Clinician name</span>
            <input
              type="text"
              value={clinicianName}
              onChange={(e) => handleClinicianChange(e.target.value)}
              onBlur={persistProfile}
              placeholder="e.g. Dr. Patel"
              className="w-full rounded-md border border-sidebar-border bg-background px-2.5 py-1.5 text-sm text-foreground focus:outline-none focus:ring-2 focus:ring-ring"
            />
          </label>

          <label className="block space-y-1 text-xs text-muted-foreground">
            <span className="font-semibold text-sidebar-foreground">Doctor ID</span>
            <input
              type="text"
              value={doctorId}
              onChange={(e) => handleDoctorIdChange(e.target.value)}
              onBlur={persistProfile}
              placeholder="e.g. DR-001"
              className="w-full rounded-md border border-sidebar-border bg-background px-2.5 py-1.5 font-mono text-sm text-foreground focus:outline-none focus:ring-2 focus:ring-ring"
            />
          </label>

          {activeTab === "cases" && (
            <div className="space-y-3 border-t border-sidebar-border pt-4">
              <p className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Case Filters
              </p>

              <label className="block space-y-1 text-xs text-muted-foreground">
                <span>Patient ID or Image ID</span>
                <div className="relative">
                  <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-muted-foreground" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Search ID..."
                    className="w-full rounded-md border border-sidebar-border bg-background py-1.5 pl-8 pr-2.5 text-sm text-foreground"
                  />
                </div>
              </label>

              <div className="grid grid-cols-2 gap-2">
                <label className="space-y-1 text-xs text-muted-foreground">
                  <span>Eye</span>
                  <select
                    value={eyeFilter}
                    onChange={(e) => setEyeFilter(e.target.value as "all" | "left" | "right")}
                    className="w-full rounded-md border border-sidebar-border bg-background px-2 py-1.5 text-sm text-foreground"
                  >
                    <option value="all">All</option>
                    <option value="left">Left</option>
                    <option value="right">Right</option>
                  </select>
                </label>
                <label className="space-y-1 text-xs text-muted-foreground">
                  <span>Status</span>
                  <select
                    value={statusFilter}
                    onChange={(e) =>
                      setStatusFilter(e.target.value as "all" | "not_graded" | "graded")
                    }
                    className="w-full rounded-md border border-sidebar-border bg-background px-2 py-1.5 text-sm text-foreground"
                  >
                    <option value="all">All</option>
                    <option value="not_graded">Not graded</option>
                    <option value="graded">Graded</option>
                  </select>
                </label>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <label className="space-y-1 text-xs text-muted-foreground">
                  <span>Min age ({minAge})</span>
                  <input
                    type="range"
                    min={0}
                    max={120}
                    value={minAge}
                    onChange={(e) => setMinAge(Math.min(Number(e.target.value), maxAge))}
                    className="w-full accent-primary"
                  />
                </label>
                <label className="space-y-1 text-xs text-muted-foreground">
                  <span>Max age ({maxAge})</span>
                  <input
                    type="range"
                    min={0}
                    max={120}
                    value={maxAge}
                    onChange={(e) => setMaxAge(Math.max(Number(e.target.value), minAge))}
                    className="w-full accent-primary"
                  />
                </label>
              </div>

              <div className="grid grid-cols-2 gap-2">
                <label className="space-y-1 text-xs text-muted-foreground">
                  <span>Clinician grade</span>
                  <select
                    value={String(clinGradeFilter)}
                    onChange={(e) =>
                      setClinGradeFilter(
                        e.target.value === "all" ? "all" : (Number(e.target.value) as DRGrade),
                      )
                    }
                    className="w-full rounded-md border border-sidebar-border bg-background px-2 py-1.5 text-xs text-foreground"
                  >
                    <option value="all">All</option>
                    {DR_GRADES.map((g) => (
                      <option key={g} value={g}>
                        {DR_SHORT_LABELS[g]}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="space-y-1 text-xs text-muted-foreground">
                  <span>AI grade (graded)</span>
                  <select
                    value={String(aiGradeFilter)}
                    onChange={(e) =>
                      setAiGradeFilter(
                        e.target.value === "all" ? "all" : (Number(e.target.value) as DRGrade),
                      )
                    }
                    className="w-full rounded-md border border-sidebar-border bg-background px-2 py-1.5 text-xs text-foreground"
                  >
                    <option value="all">All</option>
                    {DR_GRADES.map((g) => (
                      <option key={g} value={g}>
                        {DR_SHORT_LABELS[g]}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <label className="block space-y-1 text-xs text-muted-foreground">
                <span>Agreement (graded cases only)</span>
                <select
                  value={agreementFilter}
                  onChange={(e) =>
                    setAgreementFilter(e.target.value as "all" | "agree" | "disagree")
                  }
                  className="w-full rounded-md border border-sidebar-border bg-background px-2 py-1.5 text-sm text-foreground"
                >
                  <option value="all">All</option>
                  <option value="agree">Agree</option>
                  <option value="disagree">Disagree</option>
                </select>
              </label>
            </div>
          )}
        </div>
      </aside>

      <main className="min-w-0 flex-1 p-4 sm:p-6 lg:p-8">
        <div className="mx-auto max-w-6xl space-y-6">
          {loadError && <p role="alert" className="rounded-md border border-destructive p-3 text-sm text-destructive">Cases couldn't load. Refresh to try again.</p>}
          {saveError && <p role="alert" className="rounded-md border border-destructive p-3 text-sm text-destructive">{saveError}</p>}
          {!data && !loadError && <p className="text-sm text-muted-foreground">Loading cases…</p>}
          {activeTab === "cases" && (
            <>
              <div className="flex flex-wrap items-end justify-between gap-3">
                <div>
                  <h2 className="text-2xl font-bold tracking-tight text-foreground">
                    IDRiD Fundus Case List
                  </h2>
                  <p className="text-sm text-muted-foreground">
                    IDRiD images imported by your admin, plus synthetic sample cases.
                  </p>
                </div>
                <button
                  type="button"
                  disabled={!nextUngraded}
                  onClick={() => nextUngraded && openCase(nextUngraded.imageId)}
                  className="rounded-lg bg-primary px-4 py-2 text-sm font-semibold text-primary-foreground hover:opacity-90 disabled:opacity-40"
                >
                  Next ungraded
                </button>
              </div>

              <div className="grid grid-cols-3 gap-3">
                <div className="rounded-xl border border-border bg-card p-4">
                  <p className="text-xs text-muted-foreground">Matching filters</p>
                  <p className="mt-1 font-mono text-2xl font-semibold tabular-nums">
                    {filteredCases.length}
                  </p>
                </div>
                <div className="rounded-xl border border-border bg-card p-4">
                  <p className="text-xs text-muted-foreground">
                    Graded by {clinicianName || "you"}
                  </p>
                  <p className="mt-1 font-mono text-2xl font-semibold tabular-nums">
                    {gradedCount}
                  </p>
                </div>
                <div className="rounded-xl border border-border bg-card p-4">
                  <p className="text-xs text-muted-foreground">Dataset total</p>
                  <p className="mt-1 font-mono text-2xl font-semibold tabular-nums">
                    {ALL_CASES.length}
                  </p>
                </div>
              </div>

              <div className="overflow-x-auto rounded-xl border border-border bg-card">
                <table className="w-full text-left text-sm">
                  <thead className="border-b border-border bg-secondary/50 text-xs text-muted-foreground">
                    <tr>
                      <th className="px-4 py-3">Image ID</th>
                      <th className="px-4 py-3">Patient ID</th>
                      <th className="px-4 py-3">Eye</th>
                      <th className="px-4 py-3">Age</th>
                      <th className="px-4 py-3">Status</th>
                      <th className="px-4 py-3">Clinician Grade</th>
                      <th className="px-4 py-3">AI Grade</th>
                      <th className="px-4 py-3">Agreement</th>
                      <th className="px-4 py-3">Last Saved</th>
                      <th className="px-4 py-3 text-right">Viewer</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-border/60">
                    {filteredCases.map((c) => {
                      const clin = gradesByImage[c.imageId];
                      const ai = getAiScoreIfUnblinded(c.imageId, clin);
                      const agreement =
                        clin?.imageQuality === "ungradable" || (clin && ai && !hasAiGrade(ai))
                          ? "Not assessed"
                          : clin && hasAiGrade(ai)
                            ? clin.grade === ai.grade
                              ? "Agree"
                              : "Disagree"
                            : "—";
                      return (
                        <tr key={c.imageId} className="hover:bg-secondary/35">
                          <td className="px-4 py-3 font-mono font-medium">{c.imageId}</td>
                          <td className="px-4 py-3 font-mono text-muted-foreground">
                            {c.patientId}
                          </td>
                          <td className="px-4 py-3 capitalize">{c.eye === "unknown" ? "—" : c.eye}</td>
                          <td className="px-4 py-3 font-mono">{c.age ?? "—"}</td>
                          <td className="px-4 py-3">
                            <span
                              className={`inline-block rounded-full px-2 py-0.5 text-xs font-medium ${
                                clin
                                  ? "bg-primary/15 text-primary"
                                  : "bg-secondary text-muted-foreground"
                              }`}
                            >
                              {clin
                                ? clin.imageQuality === "ungradable"
                                  ? "Ungradable"
                                  : "Graded"
                                : "Not graded"}
                            </span>
                          </td>
                          <td className="px-4 py-3">
                            {clin ? (
                              clin.imageQuality === "ungradable" ? (
                                <span className="text-xs font-medium text-grade-2">
                                  Ungradable · no DR grade
                                </span>
                              ) : (
                                <GradeChip grade={clin.grade} />
                              )
                            ) : (
                              "—"
                            )}
                          </td>
                          <td className="px-4 py-3">
                            {clin && hasAiGrade(ai) ? (
                              <GradeChip grade={ai.grade} />
                            ) : clin && ai ? (
                              <span
                                className="text-xs font-medium text-grade-2"
                                title={ai.qualityReason ?? undefined}
                              >
                                Ungradable · no AI grade
                              </span>
                            ) : (
                              <span className="text-xs italic text-muted-foreground">Blinded</span>
                            )}
                          </td>
                          <td className="px-4 py-3 text-xs font-medium">{agreement}</td>
                          <td className="px-4 py-3 text-xs">
                            {clin ? (
                              <div className="space-y-0.5">
                                <p className="font-mono font-medium text-foreground">
                                  {clin.doctorId}
                                </p>
                                <p className="font-mono text-[11px] text-muted-foreground">
                                  {formatAuditTimestamp(clin.gradedAt)}
                                </p>
                              </div>
                            ) : (
                              "—"
                            )}
                          </td>
                          <td className="px-4 py-3 text-right">
                            <button
                              type="button"
                              onClick={() => openCase(c.imageId)}
                              className="rounded-md bg-primary px-3 py-1 text-xs font-semibold text-primary-foreground hover:opacity-90"
                            >
                              {clin ? "Review" : "Grade"}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </>
          )}

          {activeTab === "grade" && ALL_CASES.length > 0 && selectedId && (
            <FundusGradeView
              cases={ALL_CASES}
              selectedId={selectedId}
              clinicianName={clinicianName.trim() || "Clinician"}
              doctorId={doctorId}
              gradesByImage={gradesByImage}
              onSelectId={setSelectedId}
              onSaveGrade={handleSaveGrade}
            />
          )}

          {activeTab === "dashboard" && (
            <DashboardView
              cases={ALL_CASES}
              gradesByImage={gradesByImage}
              onOpenCase={openCase}
            />
          )}

          {activeTab === "dashboard" && (
            <ScoreCard onChanged={() => void queryClient.invalidateQueries({ queryKey: ["workbench"] })} />
          )}

          {activeTab === "dashboard" && data?.isAdmin && (
            <AdminPanel
              grades={gradesByImage}
              aiScores={data.aiScores}
              aiUngradable={data.aiUngradable}
              onChanged={() => void queryClient.invalidateQueries({ queryKey: ["workbench"] })}
            />
          )}
        </div>
      </main>
    </div>
  );
}
