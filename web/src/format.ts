/** "79%" — whole percent for headlines (never "100%" unless it is exactly 1, never "0%" unless 0). */
export function pct(p: number): string {
  if (p >= 1) return "100%";
  if (p <= 0) return "0%";
  const v = Math.round(p * 100);
  if (v >= 100) return ">99%";
  if (v <= 0) return "<1%";
  return `${v}%`;
}

/** "79.4%" — one decimal, for tables and node labels where small differences matter. */
export function pct1(p: number): string {
  if (p >= 1) return "100%";
  if (p <= 0) return "0%";
  const v = Math.round(p * 1000) / 10;
  if (v >= 100) return ">99.9%";
  if (v <= 0) return "<0.1%";
  return `${v.toFixed(1)}%`;
}

/** Fixed decimals, or an em dash for null. */
export function num(x: number | null | undefined, digits = 3): string {
  return x === null || x === undefined ? "—" : x.toFixed(digits);
}

/** "2 studies" / "1 study". */
export function studies(n: number): string {
  return n === 1 ? "1 study" : `${n} studies`;
}
