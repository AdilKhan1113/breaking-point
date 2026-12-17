import { binFor } from "../colors";
import { pct } from "../format";
import type { AnalysisResult } from "../types";

/** Phone-width replacement for the graph: every node as a row, conclusion first. */
export function ListView({ result, onToggleStudy }: { result: AnalysisResult; onToggleStudy: (id: string) => void }) {
  const nodes = result.nodes.slice().reverse();
  return (
    <ol className="list-view" aria-label="Argument as a list">
      {nodes.map((n) => {
        const p = result.node_probabilities[n.id]?.correlated ?? 0;
        const bin = binFor(p);
        const failed = result.failed_studies.includes(n.id);
        return (
          <li key={n.id} className={`list-node ${n.kind}${failed ? " failed" : ""}`}>
            <span className="list-p" style={{ background: failed ? undefined : bin.fill, color: failed ? undefined : bin.ink }}>
              {failed ? "✕" : pct(p)}
            </span>
            <span className="list-body">
              <strong>
                {n.id}
                {n.gate_label && <span className="badge">{n.gate_label}</span>}
              </strong>
              <span className="muted">{n.text}</span>
              {n.children.length > 0 && <span className="muted small">needs: {n.children.join(", ")}</span>}
            </span>
            {n.kind === "study" && (
              <button type="button" className="btn-quiet" onClick={() => onToggleStudy(n.id)} aria-pressed={failed}>
                {failed ? "Restore" : "Fail"}
              </button>
            )}
          </li>
        );
      })}
    </ol>
  );
}
