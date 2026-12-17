import { useMemo, useRef, useState } from "react";
import { addClaim, addStudy, allIds, connect, disconnect, removeNode, toYaml } from "../mapEdit";
import type { ArgumentMap, Gate, Issue } from "../types";
import { YamlEditor } from "./YamlEditor";

interface Props {
  draft: string;
  map: ArgumentMap | null;
  issues: Issue[];
  warnings: Issue[];
  examples: { name: string; title: string }[];
  selected: string | null;
  onDraft: (text: string) => void;
  onLoadExample: (name: string) => void;
  onClose: () => void;
}

export function EditorPanel({ draft, map, issues, warnings, examples, selected, onDraft, onLoadExample, onClose }: Props) {
  const fileInput = useRef<HTMLInputElement>(null);
  const [message, setMessage] = useState<string | null>(null);

  const exportYaml = () => {
    const blob = new Blob([draft], { type: "text/yaml" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${(map?.title ?? "argument").replace(/[^a-z0-9]+/gi, "-").toLowerCase()}.yaml`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const importYaml = async (file: File | undefined) => {
    if (!file) return;
    if (file.size > 500_000) {
      setMessage("That file is too large (over 500 KB).");
      return;
    }
    onDraft(await file.text());
    setMessage(`Imported ${file.name}.`);
  };

  const edit = (next: ArgumentMap, note: string) => {
    onDraft(toYaml(next));
    setMessage(`${note} (comments in the YAML are not kept after a graph edit).`);
  };

  return (
    <aside className="panel editor" aria-label="Edit the argument map">
      <div className="panel-head">
        <h2>Edit the map</h2>
        <button type="button" className="btn-quiet" onClick={onClose}>
          Close
        </button>
      </div>
      <div className="editor-actions">
        <label>
          <span className="sr-only">Load an example</span>
          <select defaultValue="" onChange={(e) => e.target.value && onLoadExample(e.target.value)}>
            <option value="" disabled>
              Load an example…
            </option>
            {examples.map((ex) => (
              <option key={ex.name} value={ex.name}>
                {ex.title}
              </option>
            ))}
          </select>
        </label>
        <button type="button" onClick={() => fileInput.current?.click()}>
          Import YAML
        </button>
        <input
          ref={fileInput}
          type="file"
          accept=".yaml,.yml,.json,text/yaml"
          hidden
          onChange={(e) => void importYaml(e.target.files?.[0])}
        />
        <button type="button" onClick={exportYaml}>
          Export YAML
        </button>
      </div>
      <YamlEditor value={draft} onChange={onDraft} label="Argument map YAML" />
      <div className="validation" aria-live="polite" data-testid="validation">
        {issues.length === 0 ? (
          <p className="ok">✓ Valid. The analysis uses this map.</p>
        ) : (
          <>
            <p className="bad">✕ Not applied yet: fix {issues.length === 1 ? "this problem" : `these ${issues.length} problems`}.</p>
            <ul>
              {issues.map((i, n) => (
                <li key={n}>
                  {i.path && <code>{i.path}</code>} {i.message}
                </li>
              ))}
            </ul>
          </>
        )}
        {warnings.length > 0 && (
          <ul className="warn-list">
            {warnings.map((w, n) => (
              <li key={n}>⚠ {w.message}</li>
            ))}
          </ul>
        )}
      </div>
      {map && <GraphEdits map={map} selected={selected} onEdit={edit} />}
      {message && (
        <p className="hint" role="status">
          {message}
        </p>
      )}
    </aside>
  );
}

function GraphEdits({ map, selected, onEdit }: { map: ArgumentMap; selected: string | null; onEdit: (m: ArgumentMap, note: string) => void }) {
  const gates = useMemo(() => [map.conclusion.id, ...(map.claims ?? []).map((c) => c.id)], [map]);
  const nodes = useMemo(() => [...(map.claims ?? []).map((c) => c.id), ...map.studies.map((s) => s.id)], [map]);
  const edges = useMemo(
    () => [...(map.claims ?? []), ...map.studies].flatMap((n) => (n.supports ?? []).map((t) => `${n.id} → ${t}`)),
    [map],
  );
  const pick = (list: string[], preferred: string | null) => (preferred && list.includes(preferred) ? preferred : list[0] ?? "");

  const [target, setTarget] = useState(gates[0] ?? "");
  const [source, setSource] = useState(pick(nodes, selected));
  const [edge, setEdge] = useState(edges[0] ?? "");
  const [gate, setGate] = useState<Gate>("AND");
  const src = pick(nodes, nodes.includes(source) ? source : selected);
  const tgt = gates.includes(target) ? target : gates[0] ?? "";
  const edg = edges.includes(edge) ? edge : edges[0] ?? "";
  const removable = pick(nodes, selected);

  return (
    <details className="graph-edits" open>
      <summary>Change the graph</summary>
      <div className="edit-row">
        <span>Add a</span>
        <button type="button" onClick={() => onEdit(addStudy(map, { supports: [tgt] }), "Added a study")}>
          study
        </button>
        <span>or a</span>
        <select value={gate} onChange={(e) => setGate(e.target.value as Gate)} aria-label="Gate of the new claim">
          <option value="AND">AND</option>
          <option value="OR">OR</option>
          <option value="KOFN">k-of-n</option>
        </select>
        <button type="button" onClick={() => onEdit(addClaim(map, { gate, k: 1, supports: [tgt] }), "Added a claim")}>
          claim
        </button>
        <span>supporting</span>
        <select value={tgt} onChange={(e) => setTarget(e.target.value)} aria-label="Node the new node supports">
          {gates.map((g) => (
            <option key={g}>{g}</option>
          ))}
        </select>
      </div>
      <div className="edit-row">
        <span>Connect</span>
        <select value={src} onChange={(e) => setSource(e.target.value)} aria-label="Supporting node">
          {nodes.map((n) => (
            <option key={n}>{n}</option>
          ))}
        </select>
        <span>supports</span>
        <select value={tgt} onChange={(e) => setTarget(e.target.value)} aria-label="Supported node">
          {gates.map((g) => (
            <option key={g}>{g}</option>
          ))}
        </select>
        <button type="button" onClick={() => onEdit(connect(map, src, tgt), `Connected ${src} → ${tgt}`)} disabled={!src || src === tgt}>
          Connect
        </button>
      </div>
      {edges.length > 0 && (
        <div className="edit-row">
          <span>Remove link</span>
          <select value={edg} onChange={(e) => setEdge(e.target.value)} aria-label="Link to remove">
            {edges.map((e) => (
              <option key={e}>{e}</option>
            ))}
          </select>
          <button
            type="button"
            onClick={() => {
              const [a, b] = edg.split(" → ");
              if (a && b) onEdit(disconnect(map, a, b), `Removed ${edg}`);
            }}
          >
            Remove
          </button>
        </div>
      )}
      {removable && allIds(map).includes(removable) && (
        <div className="edit-row">
          <span>Delete node</span>
          <strong>{removable}</strong>
          <button type="button" className="btn-danger" onClick={() => onEdit(removeNode(map, removable), `Deleted ${removable}`)}>
            Delete
          </button>
          <span className="hint">(click a node in the graph to choose another)</span>
        </div>
      )}
    </details>
  );
}
