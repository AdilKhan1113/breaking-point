import { useState } from "react";
import { pct, pct1 } from "../format";
import type { Uncertainty } from "../types";

interface Props {
  available: boolean;
  enabled: boolean;
  data: Uncertainty | null | undefined;
  pointEstimate: number;
  onEnable: () => void;
}

const W = 320;
const H = 140;
const PAD = { l: 8, r: 8, t: 22, b: 24 };
const BAR = "#2370cd";
const BAND = "#e7f0fb";

/** Histogram of P(conclusion holds) across draws of the trust scores from their Beta priors. */
export function UncertaintyView({ available, enabled, data, pointEstimate, onEnable }: Props) {
  const [hover, setHover] = useState<number | null>(null);
  if (!available) return null;
  return (
    <details
      className="uncertainty"
      onToggle={(e) => {
        if (e.currentTarget.open && !enabled) onEnable();
      }}
    >
      <summary>Uncertainty about the trust scores</summary>
      {!data ? (
        <p className="hint">{enabled ? "Sampling 2,000 plausible trust settings…" : "Open to sample the studies' Beta priors."}</p>
      ) : (
        <Histogram data={data} point={pointEstimate} hover={hover} setHover={setHover} />
      )}
    </details>
  );
}

function Histogram({
  data,
  point,
  hover,
  setHover,
}: {
  data: Uncertainty;
  point: number;
  hover: number | null;
  setHover: (i: number | null) => void;
}) {
  const counts = data.histogram_counts;
  const edges = data.histogram_edges;
  const max = Math.max(...counts, 1);
  const iw = W - PAD.l - PAD.r;
  const ih = H - PAD.t - PAD.b;
  const x = (v: number) => PAD.l + v * iw;
  const bw = iw / counts.length;
  return (
    <figure className="histogram">
      <p className="hint">
        In 90% of {data.draws.toLocaleString()} plausible trust settings, the conclusion holds with{" "}
        <strong>
          {pct(data.p05)}–{pct(data.p95)}
        </strong>{" "}
        (median {pct(data.p50)}).
      </p>
      <div className="histogram-plot">
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Histogram of P(conclusion holds); 90% of draws between ${pct(data.p05)} and ${pct(data.p95)}`}>
          <rect x={x(data.p05)} y={PAD.t - 6} width={x(data.p95) - x(data.p05)} height={ih + 6} fill={BAND} />
          <text x={(x(data.p05) + x(data.p95)) / 2} y={PAD.t - 9} textAnchor="middle" className="axis-label">
            middle 90%
          </text>
          {counts.map((c, i) => {
            const h = (c / max) * ih;
            const left = x(edges[i]!) + 1;
            const width = Math.max(bw - 2, 1);
            const top = PAD.t + ih - h;
            return (
              <g key={i} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
                <rect x={x(edges[i]!)} y={PAD.t} width={bw} height={ih} fill="transparent" />
                {c > 0 && <path d={roundedTop(left, top, width, h, Math.min(4, width / 2, h))} fill={BAR} opacity={hover === null || hover === i ? 1 : 0.5} />}
              </g>
            );
          })}
          <line x1={PAD.l} x2={W - PAD.r} y1={PAD.t + ih} y2={PAD.t + ih} stroke="#c2c2c2" />
          <line x1={x(point)} x2={x(point)} y1={PAD.t - 4} y2={PAD.t + ih} stroke="#191919" strokeWidth={2} strokeDasharray="3 3" />
          {[0, 0.5, 1].map((t) => (
            <text key={t} x={x(t)} y={H - 6} textAnchor={t === 0 ? "start" : t === 1 ? "end" : "middle"} className="axis-label">
              {pct(t)}
            </text>
          ))}
        </svg>
        {hover !== null && (
          <div className="tooltip histogram-tip" style={{ left: `${((x(edges[hover]!) + bw / 2) / W) * 100}%` }}>
            <strong>
              {pct(edges[hover]!)}–{pct(edges[hover + 1]!)}
            </strong>
            <span>
              {counts[hover]!.toLocaleString()} of {data.draws.toLocaleString()} draws
            </span>
          </div>
        )}
      </div>
      <figcaption className="hint">
        Dashed line: the figure with every trust at its point value ({pct1(point)}). Shaded: the middle 90% of draws.
        {Object.keys(data.truncated_priors).length > 0 &&
          ` Priors restricted to their shared-flaw limits: ${Object.entries(data.truncated_priors)
            .map(([s, share]) => `${s} (${pct(share)} of its prior was above)`)
            .join(", ")}.`}
      </figcaption>
      <details className="table-view">
        <summary>Show as a table</summary>
        <table>
          <thead>
            <tr>
              <th scope="col">P(holds)</th>
              <th scope="col">Draws</th>
            </tr>
          </thead>
          <tbody>
            {counts.map((c, i) => (
              <tr key={i}>
                <th scope="row">
                  {pct(edges[i]!)}–{pct(edges[i + 1]!)}
                </th>
                <td>{c}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}

/** A bar whose top corners are rounded and whose base stays square on the baseline. */
function roundedTop(x: number, y: number, w: number, h: number, r: number): string {
  if (h <= 0) return "";
  return `M${x},${y + h} V${y + r} Q${x},${y} ${x + r},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h} Z`;
}
