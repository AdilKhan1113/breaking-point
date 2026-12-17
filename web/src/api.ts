import type { AnalysisResult, Issue, Settings } from "./types";

/** Base URL of the API: VITE_API_URL in production, the dev/preview proxy otherwise. */
export const API_BASE: string = (import.meta.env.VITE_API_URL as string | undefined) ?? "/api";

export class ApiError extends Error {
  constructor(
    message: string,
    public readonly issues: Issue[],
    public readonly status: number,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError("Can't reach the analysis server.", [{ message: String(err) }], 0);
  }
  if (!res.ok) {
    let issues: Issue[] = [{ message: `HTTP ${res.status}` }];
    try {
      const body = (await res.json()) as { errors?: Issue[]; detail?: unknown };
      if (Array.isArray(body.errors)) issues = body.errors;
      else if (Array.isArray(body.detail))
        issues = (body.detail as { msg: string; loc?: unknown[] }[]).map((d) => ({
          message: d.msg,
          path: (d.loc ?? []).join("."),
        }));
    } catch {
      /* keep the generic message */
    }
    throw new ApiError(issues[0]?.message ?? "Request failed", issues, res.status);
  }
  return (await res.json()) as T;
}

export function toOptions(settings: Settings): Record<string, unknown> {
  return {
    overrides: settings.overrides,
    shock_overrides: settings.shockOverrides,
    correlation_scale: settings.scale,
    failed_studies: settings.failed,
  };
}

export function analyze(
  yaml: string,
  settings: Settings,
  signal?: AbortSignal,
  withUncertainty = false,
): Promise<AnalysisResult> {
  const options = { ...toOptions(settings), ...(withUncertainty ? { uncertainty: true } : {}) };
  return request<AnalysisResult>("/analyze", {
    method: "POST",
    body: JSON.stringify({ yaml, options }),
    signal,
  });
}

export function validate(
  yaml: string,
  signal?: AbortSignal,
): Promise<{ ok: boolean; errors: Issue[]; warnings: Issue[] }> {
  return request("/validate", { method: "POST", body: JSON.stringify({ yaml }), signal });
}

export function listExamples(): Promise<{ name: string; title: string }[]> {
  return request("/examples");
}

export function getExample(name: string): Promise<{ name: string; title: string; yaml: string }> {
  return request(`/examples/${name}`);
}
