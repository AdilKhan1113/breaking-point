import cytoscape from "cytoscape";
import type { Core, ElementDefinition, EventObject, NodeSingular, StylesheetJson } from "cytoscape";
import dagre from "cytoscape-dagre";
import { useEffect, useMemo, useRef, useState } from "react";
import { binFor, CRITICAL, FAILED_FILL, FAILED_INK, SHOCK_FILL } from "../colors";
import { pct, pct1 } from "../format";
import type { AnalysisResult } from "../types";

cytoscape.use(dagre);

const SHOCK_PREFIX = "shock/"; // "/" cannot appear in node ids, so no collisions

interface Props {
  result: AnalysisResult;
  onToggleStudy: (id: string) => void;
  onSelectNode?: (id: string) => void;
  selected?: string | null;
}

interface Hover {
  id: string;
  x: number;
  y: number;
}

function strike(text: string): string {
  // U+0336 COMBINING LONG STROKE OVERLAY: a struck-through id inside a canvas label
  return [...text].map((ch) => ch + "\u0336").join("");
}

function reducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
}

/** Structure only (ids, edges, groups): a change here re-runs the layout. */
function structureKey(r: AnalysisResult): string {
  return JSON.stringify([r.nodes.map((n) => [n.id, n.children]), r.shocks.map((s) => [s.group, s.studies])]);
}

function buildElements(r: AnalysisResult): ElementDefinition[] {
  const failed = new Set(r.failed_studies);
  const els: ElementDefinition[] = [];
  for (const n of r.nodes) {
    const p = r.node_probabilities[n.id]?.correlated ?? 0;
    const bin = binFor(p);
    const isFailed = failed.has(n.id);
    const collapsed = n.kind !== "study" && p <= 0;
    const head = n.gate_label ? `${n.id} · ${n.gate_label}` : n.id;
    let label = `${head}\n${pct(p)}`;
    if (isFailed) label = `${strike(n.id)}\nfailed`;
    else if (collapsed) label = `${head}\n✕ collapsed`;
    const classes = [n.kind, isFailed ? "failed" : "", collapsed ? "collapsed" : "", n.relevant ? "" : "irrelevant"];
    els.push({
      group: "nodes",
      data: {
        id: n.id,
        label,
        fill: isFailed ? FAILED_FILL : bin.fill,
        ink: isFailed ? FAILED_INK : bin.ink,
      },
      classes: classes.filter(Boolean).join(" "),
    });
    for (const c of n.children) {
      els.push({
        group: "edges",
        data: { id: `${c}->${n.id}`, source: c, target: n.id },
        classes: failed.has(c) ? "from-failed" : "",
      });
    }
  }
  for (const s of r.shocks) {
    const id = SHOCK_PREFIX + s.group;
    const shown = s.posterior > s.shock + 0.005 ? `${pct(s.shock)} → ${pct(s.posterior)}` : pct(s.shock);
    els.push({
      group: "nodes",
      data: { id, label: `⚡ ${s.group}\n${s.active ? shown : "off"}`, fill: SHOCK_FILL, ink: "#191919" },
      classes: `shock ${s.active ? "" : "inactive"}`,
    });
    for (const st of s.studies) {
      els.push({ group: "edges", data: { id: `${id}->${st}`, source: id, target: st }, classes: "shock-edge" });
    }
  }
  return els;
}

function stylesheet(animate: boolean): StylesheetJson {
  const transition = animate
    ? { "transition-property": "background-color, border-color, color", "transition-duration": 350 }
    : {};
  return [
    {
      selector: "node",
      style: {
        shape: "round-rectangle",
        width: 104,
        height: 52,
        "background-color": "data(fill)",
        color: "data(ink)",
        label: "data(label)",
        "text-wrap": "wrap",
        "text-max-width": "120px",
        "text-valign": "center",
        "text-halign": "center",
        "font-family": 'system-ui, -apple-system, "Segoe UI", sans-serif',
        "font-size": 13,
        "font-weight": 600,
        "line-height": 1.3,
        "border-width": 1,
        "border-color": "#9c9c9c",
        ...transition,
      },
    },
    { selector: "node.claim", style: { width: 128, height: 56, "border-width": 2, "border-color": "#666666" } },
    {
      selector: "node.conclusion",
      style: { width: 160, height: 64, "font-size": 15, "border-width": 3, "border-color": "#191919" },
    },
    { selector: "node.failed", style: { "border-style": "dashed", "border-color": "#9c9c9c" } },
    { selector: "node.collapsed", style: { "border-color": CRITICAL, "border-width": 4 } },
    { selector: "node.irrelevant", style: { opacity: 0.55 } },
    {
      selector: "node.shock",
      style: {
        shape: "round-rectangle",
        width: 168,
        height: 44,
        "text-max-width": "164px",
        "border-style": "dashed",
        "border-width": 2,
        "border-color": "#666666",
        "font-size": 12,
        "font-weight": 500,
      },
    },
    { selector: "node.shock.inactive", style: { opacity: 0.45 } },
    {
      selector: "edge",
      style: {
        width: 1.5,
        "line-color": "#9c9c9c",
        "target-arrow-color": "#9c9c9c",
        "target-arrow-shape": "triangle",
        "arrow-scale": 0.8,
        "curve-style": "bezier",
      },
    },
    { selector: "edge.from-failed", style: { "line-style": "dashed", "line-color": "#c2c2c2" } },
    {
      selector: "edge.shock-edge",
      style: { "line-style": "dashed", "line-color": "#c2c2c2", "target-arrow-shape": "none", width: 1 },
    },
    { selector: ".dim", style: { opacity: 0.18 } },
    { selector: "node.path", style: { "border-color": "#191919", "border-width": 3 } },
    { selector: "edge.path", style: { "line-color": "#191919", "target-arrow-color": "#191919", width: 2.5 } },
    { selector: "node.selected-node", style: { "overlay-color": "#257de0", "overlay-opacity": 0.18, "overlay-padding": 6 } },
  ];
}

export function GraphView({ result, onToggleStudy, onSelectNode, selected }: Props) {
  const container = useRef<HTMLDivElement>(null);
  const cyRef = useRef<Core | null>(null);
  const lastStructure = useRef<string>("");
  const handlers = useRef({ onToggleStudy, onSelectNode });
  handlers.current = { onToggleStudy, onSelectNode };
  const [hover, setHover] = useState<Hover | null>(null);
  const animate = useMemo(() => !reducedMotion(), []);

  useEffect(() => {
    if (!container.current) return;
    const cy = cytoscape({
      container: container.current,
      style: stylesheet(animate),
      wheelSensitivity: 0.3,
      minZoom: 0.3,
      maxZoom: 2.5,
      boxSelectionEnabled: false,
      autoungrabify: true,
    });
    cyRef.current = cy;
    lastStructure.current = ""; // a new instance has no elements yet (StrictMode remounts)
    cy.on("tap", "node", (e: EventObject) => {
      const node = e.target as NodeSingular;
      handlers.current.onSelectNode?.(node.id());
      if (node.hasClass("study")) handlers.current.onToggleStudy(node.id());
    });
    cy.on("mouseover", "node", (e: EventObject) => {
      const node = e.target as NodeSingular;
      const path = node.union(node.successors());
      cy.elements().not(path).addClass("dim");
      path.addClass("path");
      const pos = node.renderedPosition();
      setHover({ id: node.id(), x: pos.x, y: pos.y - node.renderedHeight() / 2 });
      if (container.current) container.current.style.cursor = node.hasClass("study") ? "pointer" : "default";
    });
    cy.on("mouseout", "node", () => {
      cy.elements().removeClass("dim path");
      setHover(null);
      if (container.current) container.current.style.cursor = "default";
    });
    cy.on("pan zoom", () => setHover(null));
    const onResize = () => cy.resize();
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      cy.destroy();
      cyRef.current = null;
    };
  }, [animate]);

  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    const els = buildElements(result);
    if (cy.elements().length === 0) lastStructure.current = "";
    const key = structureKey(result);
    if (key !== lastStructure.current) {
      lastStructure.current = key;
      cy.elements().remove();
      cy.add(els);
      cy.layout({
        name: "dagre",
        rankDir: "BT",
        nodeSep: 28,
        rankSep: 70,
        edgeSep: 10,
        animate: false,
        fit: true,
        padding: 24,
      } as cytoscape.LayoutOptions).run();
    } else {
      cy.batch(() => {
        for (const el of els) {
          const existing = cy.getElementById(el.data.id as string);
          existing.data(el.data);
          existing.classes(el.classes ?? "");
        }
      });
    }
  }, [result]);

  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.nodes().removeClass("selected-node");
    if (selected) cy.getElementById(selected).addClass("selected-node");
  }, [selected, result]);

  const tip = hover ? describe(result, hover.id) : null;
  return (
    <div className="graph-wrap">
      <div ref={container} className="graph" aria-hidden="true" data-testid="graph" />
      {tip && hover && (
        <div className="tooltip" style={{ left: hover.x, top: hover.y }} role="presentation">
          <strong>{tip.title}</strong>
          <span>{tip.text}</span>
          {tip.lines.map((l) => (
            <span key={l} className="tooltip-line">
              {l}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

function describe(r: AnalysisResult, id: string): { title: string; text: string; lines: string[] } | null {
  if (id.startsWith(SHOCK_PREFIX)) {
    const s = r.shocks.find((g) => SHOCK_PREFIX + g.group === id);
    if (!s) return null;
    const lines = [`Shared-flaw probability: ${pct1(s.shock)}`];
    if (s.active && Math.abs(s.posterior - s.shock) > 1e-4) lines.push(`Given the failed studies: ${pct1(s.posterior)}`);
    lines.push(`Affects ${s.studies.join(", ")}`);
    return { title: s.group, text: s.text || "Correlation group", lines };
  }
  const n = r.nodes.find((x) => x.id === id);
  const p = r.node_probabilities[id];
  if (!n || !p) return null;
  const lines = [`Holds: ${pct1(p.correlated)} (independent: ${pct1(p.independent)})`];
  if (n.kind === "study") lines.push(r.failed_studies.includes(id) ? "Click to restore" : "Click to mark as failed");
  else lines.push(`Needs ${n.gate_label === "AND" ? "all" : n.gate_label === "OR" ? "any one" : n.gate_label} of ${n.children.join(", ")}`);
  return { title: n.id, text: n.text, lines };
}
