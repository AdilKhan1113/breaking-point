import { useId } from "react";
import { pct } from "../format";
import { floor2, shockOf, trustOf } from "../logic";
import type { AnalysisResult, ArgumentMap, Settings } from "../types";

interface Props {
  map: ArgumentMap;
  result: AnalysisResult | null;
  settings: Settings;
  onChange: (next: Settings) => void;
  onReset: () => void;
}

export function EvidencePanel({ map, result, settings, onChange, onReset }: Props) {
  const groups = Object.entries(map.groups ?? {});
  const maxScale = result ? Math.min(3, floor2(result.limits.max_correlation_scale)) : 1;
  const dirty =
    settings.failed.length > 0 ||
    Object.keys(settings.overrides).length > 0 ||
    Object.keys(settings.shockOverrides).length > 0 ||
    settings.scale !== 1;

  return (
    <aside className="panel evidence" aria-label="The evidence">
      <div className="panel-head">
        <h2>The evidence</h2>
        <button type="button" className="btn-quiet" onClick={onReset} disabled={!dirty}>
          Reset
        </button>
      </div>
      <p className="hint">Drag a trust slider, or switch a study off to see what happens if it is wrong.</p>
      <ul className="study-list">
        {map.studies.map((s) => (
          <StudyRow
            key={s.id}
            id={s.id}
            text={s.text}
            groups={s.groups ?? []}
            value={trustOf(map, settings, s.id)}
            max={result?.limits.max_trust[s.id] ?? 1}
            failed={settings.failed.includes(s.id)}
            onValue={(v) => onChange({ ...settings, overrides: { ...settings.overrides, [s.id]: v } })}
            onFailed={(f) =>
              onChange({
                ...settings,
                failed: f ? [...settings.failed, s.id].sort() : settings.failed.filter((x) => x !== s.id),
              })
            }
          />
        ))}
      </ul>

      {groups.length > 0 && (
        <section aria-labelledby="groups-heading">
          <h3 id="groups-heading">Shared flaws</h3>
          <p className="hint">
            The chance of one flaw (a bad dataset, a lab-wide error) that breaks every study in the group at once.
          </p>
          <ul className="group-list">
            {groups.map(([name, g]) => {
              const base = shockOf(map, settings, name);
              const max = result ? Math.min(1, floor2(result.limits.max_shock[name] ?? 1)) : 1;
              const effective = base * settings.scale;
              return (
                <li key={name}>
                  <Slider
                    label={name}
                    description={g.text ?? ""}
                    value={base}
                    cap={settings.scale > 0 ? Math.min(1, floor2(max / settings.scale)) : 1}
                    display={settings.scale === 1 ? pct(base) : `${pct(base)} × ${settings.scale.toFixed(2)} = ${pct(effective)}`}
                    onValue={(v) => onChange({ ...settings, shockOverrides: { ...settings.shockOverrides, [name]: v } })}
                    testId={`shock-${name}`}
                  />
                </li>
              );
            })}
          </ul>
          <Slider
            label="Correlation strength"
            description="Scales every shared-flaw probability together (1 = as written in the map)."
            value={settings.scale}
            max={3}
            cap={Math.max(maxScale, settings.scale)}
            step={0.05}
            display={`× ${settings.scale.toFixed(2)}`}
            onValue={(v) => onChange({ ...settings, scale: v })}
            testId="scale"
          />
        </section>
      )}
    </aside>
  );
}

interface StudyRowProps {
  id: string;
  text: string;
  groups: string[];
  value: number;
  max: number;
  failed: boolean;
  onValue: (v: number) => void;
  onFailed: (f: boolean) => void;
}

function StudyRow({ id, text, groups, value, max, failed, onValue, onFailed }: StudyRowProps) {
  const cap = floor2(max);
  const capped = cap < 1;
  return (
    <li className={`study-row${failed ? " is-failed" : ""}`} data-testid={`study-${id}`}>
      <div className="study-top">
        <span className="study-id">{id}</span>
        <span className="study-text">{text}</span>
        <label className="switch">
          <input
            type="checkbox"
            role="switch"
            checked={failed}
            onChange={(e) => onFailed(e.target.checked)}
            aria-label={`Mark ${id} as failed`}
          />
          <span aria-hidden="true">{failed ? "Failed" : "Fail"}</span>
        </label>
      </div>
      <Slider
        label={`Trust in ${id}`}
        hideLabel
        value={value}
        cap={cap}
        display={pct(value)}
        disabled={failed}
        onValue={onValue}
        title={capped ? `At most ${pct(cap)}: its shared-flaw shocks alone make it fail ${pct(1 - cap)} of the time.` : undefined}
        testId={`trust-${id}`}
      />
      {groups.length > 0 && (
        <div className="chips" aria-label="Correlation groups">
          {groups.map((g) => (
            <span key={g} className="chip">
              {g}
            </span>
          ))}
        </div>
      )}
    </li>
  );
}

interface SliderProps {
  label: string;
  description?: string;
  hideLabel?: boolean;
  value: number;
  /** Track length (the scale stays fixed so thumbs don't jump). */
  max?: number;
  /** Largest allowed value; moves beyond it are clamped and the limit is shown. */
  cap?: number;
  step?: number;
  display: string;
  disabled?: boolean;
  title?: string;
  onValue: (v: number) => void;
  testId?: string;
}

function Slider({ label, description, hideLabel, value, max = 1, cap, step = 0.01, display, disabled, title, onValue, testId }: SliderProps) {
  const id = useId();
  const limit = cap ?? max;
  return (
    <div className="slider" title={title}>
      <label htmlFor={id} className={hideLabel ? "sr-only" : "slider-label"}>
        {label}
      </label>
      {description && !hideLabel && <span className="slider-desc">{description}</span>}
      <div className="slider-row">
        <input
          id={id}
          type="range"
          min={0}
          max={max}
          step={step}
          value={Math.min(value, max)}
          disabled={disabled}
          aria-valuetext={limit < max ? `${display}, at most ${limit}` : display}
          onChange={(e) => onValue(Math.min(Number(e.target.value), limit))}
          data-testid={testId}
        />
        <output htmlFor={id} className="slider-value">
          {display}
          {limit < max - 1e-9 && <span className="slider-cap">max {max === 1 ? pct(limit) : `× ${limit.toFixed(2)}`}</span>}
        </output>
      </div>
    </div>
  );
}
