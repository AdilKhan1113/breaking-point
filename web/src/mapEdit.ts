// Graph editing on the argument map: every function returns a new map (no mutation).
import { dump, load } from "js-yaml";
import type { ArgumentMap, ClaimSpec, Gate, StudySpec } from "./types";

export function parseYaml(text: string): { map: ArgumentMap | null; error: string | null } {
  try {
    const data = load(text);
    if (!data || typeof data !== "object" || Array.isArray(data)) {
      return { map: null, error: "The file must contain a mapping at the top level." };
    }
    return { map: data as ArgumentMap, error: null };
  } catch (err) {
    return { map: null, error: err instanceof Error ? err.message.split("\n")[0]! : String(err) };
  }
}

export function toYaml(map: ArgumentMap): string {
  return dump(map, { lineWidth: 100, noRefs: true, flowLevel: -1 });
}

function clone(map: ArgumentMap): ArgumentMap {
  return structuredClone(map);
}

export function allIds(map: ArgumentMap): string[] {
  return [map.conclusion.id, ...(map.claims ?? []).map((c) => c.id), ...map.studies.map((s) => s.id)];
}

/** A fresh id with the given prefix: S6, L3, … */
export function freshId(map: ArgumentMap, prefix: string): string {
  const ids = new Set(allIds(map));
  for (let i = 1; ; i++) if (!ids.has(`${prefix}${i}`)) return `${prefix}${i}`;
}

export function addStudy(map: ArgumentMap, study: Partial<StudySpec> & { supports: string[] }): ArgumentMap {
  const m = clone(map);
  m.studies.push({
    id: study.id ?? freshId(map, "S"),
    text: study.text ?? "New study",
    p: study.p ?? 0.7,
    groups: study.groups ?? [],
    supports: study.supports,
  });
  return m;
}

export function addClaim(map: ArgumentMap, claim: { id?: string; text?: string; gate: Gate; k?: number; supports: string[] }): ArgumentMap {
  const m = clone(map);
  const spec: ClaimSpec = { id: claim.id ?? freshId(map, "L"), text: claim.text ?? "New claim", gate: claim.gate, supports: claim.supports };
  if (claim.gate === "KOFN") spec.k = claim.k ?? 1;
  m.claims = [...(m.claims ?? []), spec];
  return m;
}

/** Remove a claim or study and every edge pointing at it. The conclusion can't be removed. */
export function removeNode(map: ArgumentMap, id: string): ArgumentMap {
  if (id === map.conclusion.id) return map;
  const m = clone(map);
  m.claims = (m.claims ?? []).filter((c) => c.id !== id).map((c) => ({ ...c, supports: (c.supports ?? []).filter((t) => t !== id) }));
  m.studies = m.studies.filter((s) => s.id !== id).map((s) => ({ ...s, supports: (s.supports ?? []).filter((t) => t !== id) }));
  return m;
}

/** Add the edge "source supports target". */
export function connect(map: ArgumentMap, source: string, target: string): ArgumentMap {
  const m = clone(map);
  const node = [...(m.claims ?? []), ...m.studies].find((n) => n.id === source);
  if (!node || source === target) return map;
  const supports = node.supports ?? [];
  if (!supports.includes(target)) node.supports = [...supports, target];
  return m;
}

/** Remove the edge "source supports target". */
export function disconnect(map: ArgumentMap, source: string, target: string): ArgumentMap {
  const m = clone(map);
  const node = [...(m.claims ?? []), ...m.studies].find((n) => n.id === source);
  if (node) node.supports = (node.supports ?? []).filter((t) => t !== target);
  return m;
}
