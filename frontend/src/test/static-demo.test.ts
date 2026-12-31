/** The browser-side backend of the GitHub Pages demo: same routes and shapes as api/data.py. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DEMO_TOKEN, resetStaticDemo, staticFetch, type DemoBundle } from "@/lib/static-demo";
import type { WorkbenchData } from "@/lib/workbench-data";

const BUNDLE: DemoBundle = {
  modelVersion: "clean_v1_A_ce_512@9baa4e3ef565",
  cases: [
    {
      imageId: "IDRID-I-0001",
      patientId: "P-1",
      eye: "left",
      age: 61,
      image: "images/idrid/IDRID-I-0001.jpg",
    },
    {
      imageId: "QC-NOISE-01",
      patientId: "QC-1",
      eye: "unknown",
      age: null,
      image: "images/examples/QC-NOISE-01.jpg",
    },
  ],
  aiScores: {
    "IDRID-I-0001": {
      imageId: "IDRID-I-0001",
      grade: 2,
      confidence: 0.71,
      modelVersion: "clean_v1_A_ce_512@9baa4e3ef565",
      status: "graded",
    },
    "QC-NOISE-01": {
      imageId: "QC-NOISE-01",
      grade: null,
      confidence: null,
      modelVersion: "clean_v1_A_ce_512@9baa4e3ef565",
      status: "ungradable",
      qualityReason: "noisy",
    },
  },
  reference: { "IDRID-I-0001": { imageId: "IDRID-I-0001", drGrade: 3, dmeRisk: 1 } },
};

const GRADE = {
  grade: 2,
  lesions: ["Haemorrhages"],
  imageQuality: "good",
  referable: true,
  comment: "",
};
const call = <T>(path: string, init: RequestInit = {}, token: string | null = DEMO_TOKEN) =>
  staticFetch<T>(path, init, token);
const put = (path: string, body: unknown) =>
  call(path, { method: "PUT", body: JSON.stringify(body) });

beforeEach(() => {
  resetStaticDemo();
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => Response.json(BUNDLE)),
  );
});
afterEach(() => {
  vi.unstubAllGlobals();
  localStorage.clear();
});

describe("static demo backend", () => {
  it("says it is the demo and has no accounts", async () => {
    expect(await call("/config", {}, null)).toMatchObject({
      demo: true,
      googleClientId: null,
      modelVersion: BUNDLE.modelVersion,
    });
    await expect(call("/auth/login", { method: "POST" }, null)).rejects.toMatchObject({
      status: 403,
    });
    await expect(call("/workbench", {}, null)).rejects.toMatchObject({ status: 401 });
  });

  it("keeps one guest per browser, ready to grade", async () => {
    const a = await call<{ token: string; user: { id: string } }>(
      "/auth/demo",
      { method: "POST" },
      null,
    );
    const b = await call<{ user: { id: string } }>("/auth/demo", { method: "POST" }, null);
    expect(a.token).toBe(DEMO_TOKEN);
    expect(b.user.id).toBe(a.user.id);
    const wb = await call<WorkbenchData>("/workbench");
    expect(wb.profileComplete).toBe(true);
    expect(wb.isAdmin).toBe(false);
    expect(wb.cases[0]?.imageUrl).toBe("/demo/images/idrid/IDRID-I-0001.jpg");
  });

  it("reveals the AI score and the reference grade only after the visitor's grade", async () => {
    await call("/auth/demo", { method: "POST" }, null);
    const before = await call<WorkbenchData>("/workbench");
    expect(before.aiScores).toEqual({});
    expect(before.referenceGrades).toEqual({});

    await put("/grades/IDRID-I-0001", GRADE);
    await put("/grades/IDRID-I-0001", { ...GRADE, grade: 3 });
    await put("/grades/QC-NOISE-01", { ...GRADE, imageQuality: "ungradable" });
    const after = await call<WorkbenchData>("/workbench");
    expect(after.aiScores["IDRID-I-0001"]?.grade).toBe(2);
    expect(after.referenceGrades?.["IDRID-I-0001"]?.drGrade).toBe(3);
    expect(after.aiUngradable?.["QC-NOISE-01"]?.qualityReason).toBe("noisy");
    expect(after.grades["IDRID-I-0001"]?.grade).toBe(3);
    expect(after.grades["IDRID-I-0001"]?.modifications).toHaveLength(2);
    expect(after.grades["QC-NOISE-01"]).toMatchObject({ grade: 0, referable: false });
  });

  it("refuses grading without a name and doctor ID, unknown photos and admin routes", async () => {
    await call("/auth/demo", { method: "POST" }, null);
    await expect(put("/grades/NOPE", GRADE)).rejects.toMatchObject({ status: 404 });
    await expect(call("/ground-truth")).rejects.toMatchObject({ status: 403 });
    await put("/me/profile", { fullName: "", doctorId: "" });
    await expect(put("/grades/IDRID-I-0001", GRADE)).rejects.toMatchObject({ status: 409 });
  });
});
