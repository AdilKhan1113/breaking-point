// Sequential scale for P(holds): one hue (blue), light = fragile, dark = solid.
// Steps are the reference ramp, quantised into ten bins. Step 450 is skipped because neither
// dark nor white text reaches WCAG AA (4.5:1) on it; every bin below passes with its ink.
// Red is never part of this scale: it is the reserved "critical" status (collapsed), which
// always comes with an icon and a label.

export interface Bin {
  lo: number;
  hi: number;
  fill: string;
  ink: string;
}

const STEPS = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"];
const DARK_INK = "#191919";
const LIGHT_INK = "#ffffff";

export const BINS: Bin[] = STEPS.map((fill, i) => ({
  lo: i / 10,
  hi: (i + 1) / 10,
  fill,
  ink: i <= 6 ? DARK_INK : LIGHT_INK,
}));

export const CRITICAL = "#dc3c3d";
export const FAILED_FILL = "#e7e7e7";
export const FAILED_INK = "#666666";
export const SHOCK_FILL = "#ffffff";

/** The bin for a probability (1.0 falls in the top bin). The 1e-9 tolerance keeps values
 *  that are exact in theory but not in floating point (0.7999999999 for 0.8) in their bin. */
export function binFor(p: number): Bin {
  const i = Math.min(9, Math.max(0, Math.floor(p * 10 + 1e-9)));
  return BINS[i]!;
}

function luminance(hex: string): number {
  const c = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
  const lin = c.map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
  return 0.2126 * lin[0]! + 0.7152 * lin[1]! + 0.0722 * lin[2]!;
}

/** WCAG contrast ratio between two hex colours. */
export function contrast(a: string, b: string): number {
  const [x, y] = [luminance(a), luminance(b)].sort((p, q) => q - p) as [number, number];
  return (x + 0.05) / (y + 0.05);
}
