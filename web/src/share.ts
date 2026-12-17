import { compressToEncodedURIComponent, decompressFromEncodedURIComponent } from "lz-string";
import type { Settings } from "./types";
import { DEFAULT_SETTINGS } from "./types";

export interface SharedState {
  yaml: string;
  settings: Settings;
}

/** Encode the map and settings for the URL hash ("#s=..."). */
export function encodeState(state: SharedState): string {
  return "s=" + compressToEncodedURIComponent(JSON.stringify({ v: 1, ...state }));
}

/** Decode a URL hash produced by encodeState; null if absent or corrupt. */
export function decodeState(hash: string): SharedState | null {
  const m = /(?:^#?|&)s=([^&]+)/.exec(hash);
  if (!m?.[1]) return null;
  try {
    const raw = decompressFromEncodedURIComponent(m[1]);
    if (!raw) return null;
    const data = JSON.parse(raw) as Partial<SharedState> & { v?: number };
    if (typeof data.yaml !== "string") return null;
    return { yaml: data.yaml, settings: sanitizeSettings(data.settings) };
  } catch {
    return null;
  }
}

function numberRecord(x: unknown): Record<string, number> {
  const out: Record<string, number> = {};
  if (x && typeof x === "object") {
    for (const [k, v] of Object.entries(x)) if (typeof v === "number" && Number.isFinite(v)) out[k] = v;
  }
  return out;
}

export function sanitizeSettings(x: unknown): Settings {
  if (!x || typeof x !== "object") return { ...DEFAULT_SETTINGS };
  const s = x as Partial<Settings>;
  return {
    overrides: numberRecord(s.overrides),
    shockOverrides: numberRecord(s.shockOverrides),
    scale: typeof s.scale === "number" && Number.isFinite(s.scale) ? s.scale : 1,
    failed: Array.isArray(s.failed) ? s.failed.filter((f): f is string => typeof f === "string") : [],
  };
}

const STORAGE_KEY = "breaking-point:last";

/** Save to localStorage as a convenience; never fails loudly (private mode, quota, ...). */
export function saveLocal(state: SharedState): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch {
    /* storage unavailable: ignore */
  }
}

export function loadLocal(): SharedState | null {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const data = JSON.parse(raw) as Partial<SharedState>;
    if (typeof data.yaml !== "string") return null;
    return { yaml: data.yaml, settings: sanitizeSettings(data.settings) };
  } catch {
    return null;
  }
}
