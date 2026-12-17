import { BINS, CRITICAL, FAILED_FILL } from "../colors";

export function Legend() {
  return (
    <div className="legend" aria-hidden="true">
      <span className="legend-title">P(holds)</span>
      <span className="legend-end">0%</span>
      <span className="legend-ramp">
        {BINS.map((b) => (
          <span key={b.fill} style={{ background: b.fill }} />
        ))}
      </span>
      <span className="legend-end">100%</span>
      <span className="legend-item">
        <span className="swatch" style={{ background: FAILED_FILL, borderStyle: "dashed" }} /> failed
      </span>
      <span className="legend-item">
        <span className="swatch" style={{ borderColor: CRITICAL, borderWidth: 3 }} /> ✕ collapsed
      </span>
      <span className="legend-item">
        <span className="swatch dashed" /> ⚡ shared flaw
      </span>
    </div>
  );
}
