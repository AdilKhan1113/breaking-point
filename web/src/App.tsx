import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { analyze, ApiError, getExample, listExamples, validate } from "./api";
import { EvidencePanel } from "./components/EvidencePanel";
import { GraphView } from "./components/GraphView";
import { Legend } from "./components/Legend";
import { Limits } from "./components/Limits";
import { ListView } from "./components/ListView";
import { VerdictPanel } from "./components/VerdictPanel";
import { pruneSettings, studiesToFail, textSummary, toggle } from "./logic";
import { parseYaml } from "./mapEdit";
import { decodeState, encodeState, loadLocal, saveLocal } from "./share";
import type { AnalysisResult, Issue, RankedSet, Settings } from "./types";
import { DEFAULT_SETTINGS } from "./types";

// Code-split: the editor (CodeMirror) and the maths page (KaTeX) load on demand.
const EditorPanel = lazy(() => import("./components/EditorPanel").then((m) => ({ default: m.EditorPanel })));
const HowItWorks = lazy(() => import("./components/HowItWorks").then((m) => ({ default: m.HowItWorks })));

type Route = "/" | "/how-it-works" | "/limits";
const ROUTES: Route[] = ["/", "/how-it-works", "/limits"];
const DEMO = "demo-zentrolin";

function currentRoute(): Route {
  const p = window.location.pathname.replace(/\/+$/, "") || "/";
  return (ROUTES as string[]).includes(p) ? (p as Route) : "/";
}

export default function App() {
  const [route, setRoute] = useState<Route>(currentRoute);
  const [yamlText, setYamlText] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [settings, setSettings] = useState<Settings>(DEFAULT_SETTINGS);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState(false);
  const [slow, setSlow] = useState(false);
  const [editorOpen, setEditorOpen] = useState(false);
  const [issues, setIssues] = useState<Issue[]>([]);
  const [warnings, setWarnings] = useState<Issue[]>([]);
  const [examples, setExamples] = useState<{ name: string; title: string }[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [wantUncertainty, setWantUncertainty] = useState(false);
  const [restorable] = useState(loadLocal);

  const map = useMemo(() => (yamlText ? parseYaml(yamlText).map : null), [yamlText]);

  // ---- loading a map --------------------------------------------------------------------
  const loadExample = useCallback(async (name: string) => {
    try {
      const ex = await getExample(name);
      setYamlText(ex.yaml);
      setDraft(ex.yaml);
      setSettings(DEFAULT_SETTINGS);
      setIssues([]);
      setWarnings([]);
      setError(null);
    } catch (err) {
      setError(err instanceof ApiError ? err : new ApiError(String(err), [], 0));
    }
  }, []);

  useEffect(() => {
    const shared = decodeState(window.location.hash);
    if (shared) {
      setYamlText(shared.yaml);
      setDraft(shared.yaml);
      setSettings(shared.settings);
    } else {
      void loadExample(DEMO);
    }
    listExamples()
      .then(setExamples)
      .catch(() => setExamples([]));
    const onPop = () => setRoute(currentRoute());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, [loadExample]);

  // ---- analysis (debounced; stale requests are aborted) ----------------------------------
  const controller = useRef<AbortController | null>(null);
  useEffect(() => {
    if (yamlText === null) return;
    const timer = window.setTimeout(() => {
      controller.current?.abort();
      const ctl = new AbortController();
      controller.current = ctl;
      setLoading(true);
      const slowTimer = window.setTimeout(() => setSlow(true), 3000);
      analyze(yamlText, settings, ctl.signal, wantUncertainty)
        .then((r) => {
          setResult(r);
          setError(null);
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setError(err instanceof ApiError ? err : new ApiError(String(err), [], 0));
        })
        .finally(() => {
          window.clearTimeout(slowTimer);
          if (controller.current === ctl) {
            setLoading(false);
            setSlow(false);
          }
        });
    }, 90);
    return () => window.clearTimeout(timer);
  }, [yamlText, settings, wantUncertainty]);

  // ---- live validation of the editor draft ----------------------------------------------
  useEffect(() => {
    if (!editorOpen || draft === yamlText) return;
    const local = parseYaml(draft);
    if (local.error) {
      setIssues([{ message: local.error, code: "yaml" }]);
      return;
    }
    const ctl = new AbortController();
    const timer = window.setTimeout(() => {
      validate(draft, ctl.signal)
        .then((v) => {
          setIssues(v.errors);
          setWarnings(v.warnings);
          if (v.ok && local.map) {
            setYamlText(draft);
            setSettings((s) => pruneSettings(s, local.map!));
          }
        })
        .catch((err: unknown) => {
          if (!(err instanceof DOMException && err.name === "AbortError"))
            setIssues([{ message: err instanceof Error ? err.message : String(err) }]);
        });
    }, 300);
    return () => {
      window.clearTimeout(timer);
      ctl.abort();
    };
  }, [draft, editorOpen, yamlText]);

  // ---- sharing and convenience storage ---------------------------------------------------
  useEffect(() => {
    if (yamlText === null) return;
    const timer = window.setTimeout(() => {
      const hash = encodeState({ yaml: yamlText, settings });
      window.history.replaceState(null, "", `${window.location.pathname}#${hash}`);
      saveLocal({ yaml: yamlText, settings });
    }, 400);
    return () => window.clearTimeout(timer);
  }, [yamlText, settings]);

  const copyLink = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      window.prompt("Copy this link:", window.location.href);
    }
  };

  const navigate = (to: Route) => (e: React.MouseEvent) => {
    e.preventDefault();
    window.history.pushState(null, "", `${to}${window.location.hash}`);
    setRoute(to);
    window.scrollTo(0, 0);
  };

  // ---- interactions ----------------------------------------------------------------------
  const onToggleStudy = useCallback((id: string) => {
    setSettings((s) => ({ ...s, failed: toggle(s.failed, id) }));
  }, []);
  const onFailSet = (set: RankedSet) => {
    if (result) setSettings((s) => ({ ...s, failed: studiesToFail(set, result) }));
  };
  const openExample = (name: string) => {
    void loadExample(name);
    window.history.pushState(null, "", "/");
    setRoute("/");
  };

  const settingsError = error && error.status === 422 ? error : null;
  const fatal = error && !settingsError && !result ? error : null;

  return (
    <div className="app">
      <a href="#main" className="skip-link">
        Skip to content
      </a>
      <header className="top">
        <a href="/" className="brand" onClick={navigate("/")}>
          <img src="/favicon.svg" alt="" width={28} height={28} />
          <span>
            <strong>Breaking Point</strong>
            <span className="tagline">How many studies must fail before a conclusion collapses?</span>
          </span>
        </a>
        <nav aria-label="Pages">
          <a href="/" onClick={navigate("/")} aria-current={route === "/" ? "page" : undefined}>
            Analyse
          </a>
          <a href="/how-it-works" onClick={navigate("/how-it-works")} aria-current={route === "/how-it-works" ? "page" : undefined}>
            How it works
          </a>
          <a href="/limits" onClick={navigate("/limits")} aria-current={route === "/limits" ? "page" : undefined}>
            Limits
          </a>
        </nav>
        {route === "/" && (
          <div className="top-actions">
            <button type="button" onClick={() => setEditorOpen((o) => !o)} aria-pressed={editorOpen}>
              {editorOpen ? "Close editor" : "Edit map"}
            </button>
            <button type="button" onClick={() => void copyLink()}>
              {copied ? "Link copied" : "Copy link"}
            </button>
          </div>
        )}
      </header>

      <main id="main">
        {route === "/how-it-works" && (
          <Suspense fallback={<p className="loading-note">Loading…</p>}>
            <HowItWorks onOpenExample={openExample} />
          </Suspense>
        )}
        {route === "/limits" && <Limits />}
        {route === "/" && (
          <>
            {fatal && (
              <div className="banner error" role="alert">
                <strong>{fatal.message}</strong>
                {fatal.status === 0 && " Start the API with `uv run uvicorn api.main:app` or check VITE_API_URL."}
                <button type="button" onClick={() => (yamlText ? setSettings({ ...settings }) : void loadExample(DEMO))}>
                  Retry
                </button>
              </div>
            )}
            {slow && !result && (
              <div className="banner" role="status">
                Waking up the analysis server. Free hosting can take up to a minute after a quiet spell.
              </div>
            )}
            {settingsError && (
              <div className="banner error" role="alert">
                {settingsError.issues.map((i) => i.message).join(" ")}
              </div>
            )}
            {!result && !fatal && <p className="loading-note">Loading the demo…</p>}
            {result && map && (
              <div className={`layout${editorOpen ? " with-editor" : ""}`}>
                {editorOpen ? (
                  <Suspense fallback={<aside className="panel">Loading the editor…</aside>}>
                  <EditorPanel
                    draft={draft}
                    map={parseYaml(draft).map ?? map}
                    issues={issues}
                    warnings={warnings}
                    examples={examples}
                    selected={selected}
                    onDraft={setDraft}
                    onLoadExample={(n) => void loadExample(n)}
                    onClose={() => setEditorOpen(false)}
                  />
                  </Suspense>
                ) : (
                  <EvidencePanel
                    map={map}
                    result={result}
                    settings={settings}
                    onChange={setSettings}
                    onReset={() => setSettings(DEFAULT_SETTINGS)}
                  />
                )}
                <section className="center" aria-labelledby="map-title">
                  <div className="center-head">
                    <h1 id="map-title">{result.title}</h1>
                    {restorable && restorable.yaml !== yamlText && (
                      <button
                        type="button"
                        className="btn-quiet"
                        onClick={() => {
                          setYamlText(restorable.yaml);
                          setDraft(restorable.yaml);
                          setSettings(restorable.settings);
                        }}
                      >
                        Restore last session
                      </button>
                    )}
                  </div>
                  {map.description && <p className="muted">{map.description}</p>}
                  <Legend />
                  <GraphView result={result} onToggleStudy={onToggleStudy} onSelectNode={setSelected} selected={editorOpen ? selected : null} />
                  <ListView result={result} onToggleStudy={onToggleStudy} />
                  <details className="text-summary">
                    <summary>Read the graph as text</summary>
                    <ul>
                      {textSummary(result).map((line, i) => (
                        <li key={i}>{line}</li>
                      ))}
                    </ul>
                  </details>
                  <p className="hint center-hint">
                    Click a study to mark it as failed. Hover any node to trace its path to the conclusion.
                  </p>
                </section>
                <VerdictPanel
                  result={result}
                  loading={loading}
                  onFailSet={onFailSet}
                  hasPriors={map.studies.some((s) => s.beta)}
                  uncertaintyOn={wantUncertainty}
                  onUncertainty={() => setWantUncertainty(true)}
                />
              </div>
            )}
          </>
        )}
      </main>
      <footer className="foot">
        <p>
          Breaking Point measures how fragile an argument is, given the trust you put in. It is not a truth meter.{" "}
          <a href="/limits" onClick={navigate("/limits")}>
            Read the limits
          </a>
          .
        </p>
      </footer>
    </div>
  );
}
