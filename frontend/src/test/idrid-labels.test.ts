import { describe, expect, it } from "vitest";
import { parseIdridLabels } from "@/lib/workbench-data";

describe("IDRiD label import", () => {
  it("reads image name, DR grade and macular edema risk", () => {
    const csv =
      "Image name,Retinopathy grade,Risk of macular edema \nIDRiD_001,3,2\nIDRiD_002.jpg,0,0\nbad,9,1\n";
    expect(parseIdridLabels(csv)).toEqual([
      { imageId: "IDRiD_001", drGrade: 3, dmeRisk: 2 },
      { imageId: "IDRiD_002", drGrade: 0, dmeRisk: 0 },
    ]);
  });
});
