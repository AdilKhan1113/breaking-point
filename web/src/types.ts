// Mirrors breakingpoint/report.py (AnalysisResult) and breakingpoint/model.py (ArgumentMap).

export type Gate = "AND" | "OR" | "KOFN";

export interface StudySpec {
  id: string;
  text: string;
  p: number;
  groups?: string[];
  supports?: string[];
  citation?: string;
  doi?: string;
  url?: string;
  notes?: string;
  beta?: { alpha: number; beta: number };
}

export interface ClaimSpec {
  id: string;
  text: string;
  gate: Gate;
  k?: number;
  supports?: string[];
}

export interface ArgumentMap {
  version: 1;
  title: string;
  description?: string;
  conclusion: { id: string; text: string; gate: Gate; k?: number };
  claims?: ClaimSpec[];
  studies: StudySpec[];
  groups?: Record<string, { shock: number; text?: string }>;
}

export interface Issue {
  level?: string;
  code?: string;
  message: string;
  path?: string;
}

export interface SetMember {
  id: string;
  kind: "study" | "shock";
  label: string;
}

export interface RankedSet {
  members: SetMember[];
  size: number;
  probability: number;
}

export interface Interval {
  estimate: number;
  low: number;
  high: number;
  samples: number;
  accepted_samples: number;
  seed: number;
  confidence: number;
}

export interface ImportanceRow {
  study: string;
  text: string;
  p: number | null;
  p_if_holds: number | null;
  p_if_fails: number | null;
  birnbaum: number | null;
  criticality: number | null;
  fussell_vesely: number | null;
  raw: number | null;
  rrw: number | null;
  replication_value: number | null;
  rank: number | null;
  undefined: Record<string, string>;
}

export interface GraphNode {
  id: string;
  kind: "study" | "claim" | "conclusion";
  text: string;
  gate: Gate | null;
  gate_label: string;
  threshold: number;
  children: string[];
  parents: string[];
  relevant: boolean;
  groups: string[];
}

export interface Shock {
  group: string;
  text: string;
  shock: number;
  posterior: number;
  studies: string[];
  active: boolean;
}

export interface AnalysisResult {
  title: string;
  conclusion: string;
  method_used: "exact" | "montecarlo";
  p_holds_independent: number;
  p_holds_correlated: number;
  p_fails_independent: number;
  p_fails_correlated: number;
  gap_points: number;
  gap_sentence: string;
  bdd_nodes: Record<string, number> | null;
  mc_interval: Record<string, Interval> | null;
  breaking_point_number: number | null;
  breaking_point_number_correlated: number | null;
  breaking_point_sentence: string;
  min_cut_sets: RankedSet[];
  min_cut_sets_correlated: RankedSet[];
  total_cut_sets: number;
  total_cut_sets_correlated: number;
  min_path_sets: RankedSet[];
  total_path_sets: number;
  truncated: boolean;
  truncation: Record<string, boolean>;
  importance: ImportanceRow[];
  importance_model: "independent" | "correlated";
  replicate_next: { study: string; text: string; replication_value: number; reason: string }[];
  node_probabilities: Record<string, { independent: number; correlated: number }>;
  nodes: GraphNode[];
  shocks: Shock[];
  limits: {
    max_trust: Record<string, number>;
    max_shock: Record<string, number>;
    max_correlation_scale: number;
  };
  failed_studies: string[];
  collapsed: boolean;
  warnings: string[];
  elapsed_ms: number;
  uncertainty?: Record<string, Uncertainty> | null;
}

export interface Uncertainty {
  draws: number;
  seed: number;
  mean: number;
  p05: number;
  p50: number;
  p95: number;
  histogram_edges: number[];
  histogram_counts: number[];
  uncertain_studies: string[];
  truncated_priors: Record<string, number>;
}

/** What the user has changed on top of the map's own values. */
export interface Settings {
  overrides: Record<string, number>;
  shockOverrides: Record<string, number>;
  scale: number;
  failed: string[];
}

export const DEFAULT_SETTINGS: Settings = { overrides: {}, shockOverrides: {}, scale: 1, failed: [] };
