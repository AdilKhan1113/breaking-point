import { num, pct, pct1 } from "../format";
import type { AnalysisResult, ImportanceRow, RankedSet } from "../types";
import { UncertaintyView } from "./UncertaintyView";

interface Props {
  result: AnalysisResult;
  loading: boolean;
  onFailSet: (set: RankedSet) => void;
  hasPriors: boolean;
  uncertaintyOn: boolean;
  onUncertainty: () => void;
}

const MEANING: Record<string, string> = {
  birnbaum: "How much the conclusion swings on this study",
  criticality: "Given the conclusion failed, how likely this study was the reason",
  fussell_vesely: "Share of failure risk involving this study",
  raw: "How much worse things get if this study is proven wrong",
  rrw: "How much better things get if this study is confirmed",
  replication_value: "Expected change in our confidence from finding out whether this study holds",
};

const COLUMNS: { key: keyof ImportanceRow; label: string }[] = [
  { key: "birnbaum", label: "Birnbaum" },
  { key: "criticality", label: "Criticality" },
  { key: "fussell_vesely", label: "Fussell–Vesely" },
  { key: "raw", label: "RAW" },
  { key: "rrw", label: "RRW" },
  { key: "replication_value", label: "Replication value" },
];

export function VerdictPanel({ result, loading, onFailSet, hasPriors, uncertaintyOn, onUncertainty }: Props) {
  const p = result.p_holds_correlated;
  const collapsed = result.collapsed || p <= 0;
  const cuts = result.min_cut_sets_correlated.slice(0, 5);
  const bp = result.breaking_point_number;
  return (
    <aside className="panel verdict" aria-label="The verdict" aria-busy={loading}>
      <h2 className="sr-only">The verdict</h2>
      <section className={`headline${collapsed ? " is-collapsed" : ""}`} aria-live="polite">
        <div className="headline-label">P(conclusion holds)</div>
        <div className="headline-number" data-testid="p-holds">
          {collapsed && (
            <span className="status-icon" aria-hidden="true">
              ✕
            </span>
          )}
          {pct(p)}
        </div>
        {collapsed ? (
          <div className="status critical" role="status">
            Collapsed: the failed studies bring the conclusion down.
          </div>
        ) : (
          <div className="headline-sub">allowing for shared flaws</div>
        )}
        <dl className="compare">
          <div>
            <dt>With shared flaws</dt>
            <dd>{pct1(result.p_holds_correlated)}</dd>
          </div>
          <div>
            <dt>If studies were independent</dt>
            <dd>{pct1(result.p_holds_independent)}</dd>
          </div>
        </dl>
        {!collapsed && (
          <p className="gap" data-testid="gap-sentence">
            {result.gap_sentence}
          </p>
        )}
      </section>

      <section aria-labelledby="bp-heading">
        <h3 id="bp-heading">
          Breaking point{bp !== null && <span className="bp-number">{bp}</span>}
        </h3>
        <p data-testid="bp-sentence">{result.breaking_point_sentence}</p>
        {cuts.length > 0 && cuts[0]!.size > 0 && (
          <>
            <p className="hint">The smallest ways it breaks. Click one to fail it in the graph.</p>
            <ul className="cut-chips">
              {cuts.map((c) => (
                <li key={c.members.map((m) => m.kind + m.id).join("+")}>
                  <button type="button" className="cut-chip" onClick={() => onFailSet(c)} data-testid="cut-chip">
                    {c.members.map((m, i) => (
                      <span key={m.kind + m.id}>
                        {i > 0 && <span className="plus"> + </span>}
                        <span className={m.kind === "shock" ? "member shock" : "member"}>
                          {m.kind === "shock" ? `⚡ ${m.id}` : m.id}
                        </span>
                      </span>
                    ))}
                    <span className="chip-prob">{pct1(c.probability)}</span>
                  </button>
                </li>
              ))}
            </ul>
            {result.total_cut_sets_correlated > cuts.length && (
              <p className="hint">
                {result.total_cut_sets_correlated.toLocaleString()} minimal cut sets in total
                {result.truncated ? " (list truncated)" : ""}.
              </p>
            )}
          </>
        )}
      </section>

      <section aria-labelledby="rep-heading">
        <h3 id="rep-heading">Replicate next</h3>
        {result.replicate_next.length === 0 ? (
          <p className="hint">No remaining study would change the verdict.</p>
        ) : (
          <ol className="replicate" data-testid="replicate-next">
            {result.replicate_next.map((r) => (
              <li key={r.study}>
                <strong>{r.study}</strong> <span className="muted">{r.text}</span>
                <p>{r.reason}</p>
              </li>
            ))}
          </ol>
        )}
      </section>

      <UncertaintyView
        available={hasPriors && !collapsed}
        enabled={uncertaintyOn}
        data={result.uncertainty?.correlated}
        pointEstimate={result.p_holds_correlated}
        onEnable={onUncertainty}
      />

      <details className="importance">
        <summary>All importance measures</summary>
        <div className="table-scroll">
          <table>
            <caption className="sr-only">Importance measures per study ({result.importance_model} model)</caption>
            <thead>
              <tr>
                <th scope="col">Study</th>
                <th scope="col">
                  <abbr title="P(study holds), given any failures marked">p</abbr>
                </th>
                {COLUMNS.map((c) => (
                  <th key={c.key} scope="col">
                    <abbr title={MEANING[c.key]}>{c.label}</abbr>
                  </th>
                ))}
                <th scope="col">Rank</th>
              </tr>
            </thead>
            <tbody>
              {result.importance.map((row) => (
                <tr key={row.study}>
                  <th scope="row" title={row.text}>
                    {row.study}
                  </th>
                  <td>{num(row.p, 2)}</td>
                  {COLUMNS.map((c) => {
                    const v = row[c.key] as number | null;
                    const why = row.undefined[c.key as string];
                    return (
                      <td key={c.key} title={v === null ? why : undefined}>
                        {num(v)}
                      </td>
                    );
                  })}
                  <td>{row.rank ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="hint">Hover a column name for its meaning, and a dash for why it is undefined.</p>
      </details>

      <details className="method">
        <summary>How these numbers were computed</summary>
        {result.method_used === "exact" ? (
          <p>
            Exact, from binary decision diagrams
            {result.bdd_nodes && ` (${result.bdd_nodes.independent} and ${result.bdd_nodes.correlated} nodes)`}, in{" "}
            {Math.round(result.elapsed_ms)} ms.
          </p>
        ) : (
          <p>
            Monte Carlo estimate (the exact diagram grew too large).
            {result.mc_interval?.correlated &&
              ` 95% interval ${pct1(result.mc_interval.correlated.low)}–${pct1(result.mc_interval.correlated.high)} from ${result.mc_interval.correlated.accepted_samples.toLocaleString()} samples, seed ${result.mc_interval.correlated.seed}.`}
          </p>
        )}
      </details>

      {result.warnings.length > 0 && (
        <ul className="warnings" aria-label="Warnings">
          {result.warnings.map((w) => (
            <li key={w}>{w}</li>
          ))}
        </ul>
      )}
    </aside>
  );
}
