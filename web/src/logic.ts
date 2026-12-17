import type { AnalysisResult, ArgumentMap, RankedSet, Settings } from "./types";

/** Studies to mark failed when a cut-set chip is clicked: its studies, plus every study a
 *  shocked group would break (a shock member means "this shared flaw happened"). */
export function studiesToFail(set: RankedSet, result: AnalysisResult): string[] {
  const out = new Set<string>();
  for (const m of set.members) {
    if (m.kind === "study") out.add(m.id);
    else for (const s of result.shocks.find((g) => g.group === m.id)?.studies ?? []) out.add(s);
  }
  return [...out].sort();
}

/** Drop settings that point at studies or groups no longer in the map. */
export function pruneSettings(settings: Settings, map: ArgumentMap): Settings {
  const studies = new Set(map.studies.map((s) => s.id));
  const groups = new Set(Object.keys(map.groups ?? {}));
  const keep = <T,>(rec: Record<string, T>, ok: Set<string>) =>
    Object.fromEntries(Object.entries(rec).filter(([k]) => ok.has(k)));
  return {
    overrides: keep(settings.overrides, studies),
    shockOverrides: keep(settings.shockOverrides, groups),
    scale: settings.scale,
    failed: settings.failed.filter((f) => studies.has(f)),
  };
}

/** The trust value currently in force for a study. */
export function trustOf(map: ArgumentMap, settings: Settings, id: string): number {
  return settings.overrides[id] ?? map.studies.find((s) => s.id === id)?.p ?? 0;
}

/** The (unscaled) shock currently in force for a group. */
export function shockOf(map: ArgumentMap, settings: Settings, group: string): number {
  return settings.shockOverrides[group] ?? map.groups?.[group]?.shock ?? 0;
}

export function toggle(list: string[], id: string): string[] {
  return list.includes(id) ? list.filter((x) => x !== id) : [...list, id].sort();
}

/** Floor a value to 2 decimals so a slider never exceeds a cap by rounding. */
export function floor2(x: number): number {
  return Math.floor(x * 100 + 1e-9) / 100;
}

/** Plain-text summary of the analysis for screen readers and the phone list view. */
export function textSummary(result: AnalysisResult): string[] {
  const lines: string[] = [];
  const pc = (p: number) => `${Math.round(p * 100)} percent`;
  lines.push(
    `${result.title}. The conclusion holds with probability ${pc(result.p_holds_correlated)} allowing for shared flaws, ` +
      `and ${pc(result.p_holds_independent)} if every study were independent. ${result.gap_sentence}`,
  );
  lines.push(result.breaking_point_sentence);
  const byId = new Map(result.nodes.map((n) => [n.id, n]));
  for (const n of result.nodes.slice().reverse()) {
    const p = result.node_probabilities[n.id]?.correlated ?? 0;
    const kids = n.children.map((c) => byId.get(c)?.id ?? c).join(", ");
    const failed = result.failed_studies.includes(n.id) ? " Marked as failed." : "";
    if (n.kind === "study") lines.push(`Study ${n.id}, ${n.text}: holds with ${pc(p)}.${failed}`);
    else lines.push(`${n.kind === "conclusion" ? "Conclusion" : "Claim"} ${n.id}, ${n.text}: ${n.gate_label} of ${kids}; holds with ${pc(p)}.`);
  }
  if (result.replicate_next[0]) lines.push(`Replicate next: ${result.replicate_next[0].study}. ${result.replicate_next[0].reason}`);
  return lines;
}
