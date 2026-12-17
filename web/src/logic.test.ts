import { describe, expect, it } from "vitest";
import { BINS, binFor, contrast } from "./colors";
import { num, pct, pct1, studies } from "./format";
import { floor2, pruneSettings, studiesToFail, textSummary, toggle, trustOf, shockOf } from "./logic";
import { addClaim, addStudy, connect, disconnect, freshId, parseYaml, removeNode, toYaml } from "./mapEdit";
import { decodeState, encodeState, sanitizeSettings } from "./share";
import type { AnalysisResult, ArgumentMap } from "./types";
import { DEFAULT_SETTINGS } from "./types";

const MAP: ArgumentMap = {
  version: 1,
  title: "t",
  conclusion: { id: "C", text: "c", gate: "OR" },
  claims: [{ id: "L1", text: "l1", gate: "AND", supports: ["C"] }],
  studies: [
    { id: "S1", text: "s1", p: 0.8, groups: ["g"], supports: ["L1"] },
    { id: "S2", text: "s2", p: 0.6, supports: ["L1", "C"] },
  ],
  groups: { g: { shock: 0.1 } },
};

describe("colour scale", () => {
  it("bins probabilities, keeping float-noisy exact values in their bin", () => {
    expect(binFor(0)).toBe(BINS[0]);
    expect(binFor(1)).toBe(BINS[9]);
    expect(binFor(0.7999999999999)).toBe(BINS[8]);
    expect(binFor(0.8)).toBe(BINS[8]);
    expect(binFor(-1)).toBe(BINS[0]);
  });
  it("every bin's label ink reaches WCAG AA (4.5:1)", () => {
    for (const b of BINS) expect(contrast(b.fill, b.ink)).toBeGreaterThanOrEqual(4.5);
  });
  it("the scale is monotone: darker for higher probability", () => {
    const lum = BINS.map((b) => contrast(b.fill, "#ffffff"));
    for (let i = 1; i < lum.length; i++) expect(lum[i]!).toBeGreaterThan(lum[i - 1]!);
  });
});

describe("formatting", () => {
  it("never rounds to a misleading 0% or 100%", () => {
    expect(pct(0.7938)).toBe("79%");
    expect(pct(0.999)).toBe(">99%");
    expect(pct(0.001)).toBe("<1%");
    expect(pct(1)).toBe("100%");
    expect(pct(0)).toBe("0%");
    expect(pct1(0.7938)).toBe("79.4%");
    expect(pct1(0.99999)).toBe(">99.9%");
    expect(pct1(0.00001)).toBe("<0.1%");
    expect(pct1(1)).toBe("100%");
    expect(pct1(0)).toBe("0%");
    expect(num(null)).toBe("—");
    expect(num(0.12345)).toBe("0.123");
    expect(studies(1)).toBe("1 study");
    expect(studies(3)).toBe("3 studies");
  });
});

describe("share links", () => {
  it("round-trips the map and settings through the URL hash", () => {
    const state = { yaml: "title: x\n", settings: { ...DEFAULT_SETTINGS, failed: ["S1"], scale: 1.5 } };
    const hash = encodeState(state);
    expect(hash.startsWith("s=")).toBe(true);
    expect(decodeState("#" + hash)).toEqual(state);
  });
  it("rejects corrupt or missing state", () => {
    expect(decodeState("")).toBeNull();
    expect(decodeState("#s=%%%")).toBeNull();
    expect(decodeState("#other=1")).toBeNull();
  });
  it("sanitises settings from untrusted input", () => {
    expect(sanitizeSettings({ overrides: { a: "x", b: 0.5 }, scale: "big", failed: [1, "S1"] })).toEqual({
      overrides: { b: 0.5 },
      shockOverrides: {},
      scale: 1,
      failed: ["S1"],
    });
    expect(sanitizeSettings(null)).toEqual(DEFAULT_SETTINGS);
  });
});

describe("map editing", () => {
  it("parses YAML and reports syntax errors", () => {
    expect(parseYaml(toYaml(MAP)).map).toEqual(MAP);
    expect(parseYaml("a: [1,").error).toBeTruthy();
    expect(parseYaml("- 1\n- 2").error).toMatch(/mapping/);
  });
  it("adds, connects, disconnects and removes nodes without mutating", () => {
    const before = JSON.stringify(MAP);
    const m1 = addStudy(MAP, { supports: ["L1"] });
    expect(m1.studies.at(-1)!.id).toBe("S3");
    const m2 = addClaim(m1, { gate: "KOFN", k: 2, supports: ["C"] });
    expect(m2.claims!.at(-1)).toMatchObject({ id: "L2", gate: "KOFN", k: 2 });
    const m3 = connect(m2, "S3", "L2");
    expect(m3.studies.find((s) => s.id === "S3")!.supports).toEqual(["L1", "L2"]);
    expect(connect(m3, "S3", "L2")).toEqual(m3);
    const m4 = disconnect(m3, "S3", "L1");
    expect(m4.studies.find((s) => s.id === "S3")!.supports).toEqual(["L2"]);
    const m5 = removeNode(m4, "L2");
    expect(m5.claims!.map((c) => c.id)).toEqual(["L1"]);
    expect(m5.studies.find((s) => s.id === "S3")!.supports).toEqual([]);
    expect(removeNode(m5, "C")).toBe(m5);
    expect(freshId(MAP, "S")).toBe("S3");
    expect(JSON.stringify(MAP)).toBe(before);
  });
});

describe("interaction logic", () => {
  const result = {
    shocks: [{ group: "g", text: "", shock: 0.1, posterior: 0.1, studies: ["S1", "S4"], active: true }],
  } as unknown as AnalysisResult;
  it("a shock member in a cut set fails every study of its group", () => {
    const set = { members: [{ id: "S2", kind: "study" as const, label: "" }, { id: "g", kind: "shock" as const, label: "" }], size: 2, probability: 0.1 };
    expect(studiesToFail(set, result)).toEqual(["S1", "S2", "S4"]);
  });
  it("prunes settings that refer to removed studies or groups", () => {
    const s = { overrides: { S1: 0.5, gone: 0.2 }, shockOverrides: { g: 0.2, h: 0.1 }, scale: 2, failed: ["S2", "gone"] };
    expect(pruneSettings(s, MAP)).toEqual({ overrides: { S1: 0.5 }, shockOverrides: { g: 0.2 }, scale: 2, failed: ["S2"] });
  });
  it("reads effective values and toggles", () => {
    expect(trustOf(MAP, DEFAULT_SETTINGS, "S1")).toBe(0.8);
    expect(trustOf(MAP, { ...DEFAULT_SETTINGS, overrides: { S1: 0.3 } }, "S1")).toBe(0.3);
    expect(shockOf(MAP, DEFAULT_SETTINGS, "g")).toBe(0.1);
    expect(shockOf(MAP, DEFAULT_SETTINGS, "nope")).toBe(0);
    expect(toggle(["a"], "b")).toEqual(["a", "b"]);
    expect(toggle(["a", "b"], "a")).toEqual(["b"]);
    expect(floor2(0.819999)).toBe(0.81);
    expect(floor2(0.82)).toBe(0.82);
  });
  it("summarises the result as text for screen readers", () => {
    const r = {
      title: "T",
      p_holds_correlated: 0.5,
      p_holds_independent: 0.6,
      gap_sentence: "Gap.",
      breaking_point_sentence: "Breaks at 2.",
      nodes: [
        { id: "S1", kind: "study", text: "s1", gate_label: "", children: [] },
        { id: "C", kind: "conclusion", text: "c", gate_label: "OR", children: ["S1"] },
      ],
      node_probabilities: { S1: { correlated: 0.8 }, C: { correlated: 0.5 } },
      failed_studies: ["S1"],
      replicate_next: [{ study: "S1", reason: "Because." }],
    } as unknown as AnalysisResult;
    const lines = textSummary(r);
    expect(lines[0]).toContain("50 percent");
    expect(lines.some((l) => l.includes("Conclusion C") && l.includes("OR of S1"))).toBe(true);
    expect(lines.some((l) => l.includes("Marked as failed"))).toBe(true);
    expect(lines.at(-1)).toContain("Replicate next: S1");
  });
});
