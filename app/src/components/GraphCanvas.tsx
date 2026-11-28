// SPDX-License-Identifier: AGPL-3.0-or-later

import React, { useState } from "react";
import type { ArchitectureGraph, GraphNode } from "../types/modelviz";
import { formatBytes, formatParams } from "../utils/format";

interface GraphCanvasProps {
  graph: ArchitectureGraph;
  selectedNodeId: string | null;
  onSelectNode: (node: GraphNode) => void;
}

function kindBadgeColor(kind: string): string {
  switch (kind) {
    case "mamba2":
      return "#10b981";
    case "gated_deltanet":
    case "hybrid_cycle":
      return "#06b6d4";
    case "moe":
    case "moe_transformer":
      return "#f59e0b";
    case "attention":
    case "transformer":
      return "#6366f1";
    case "diffusion_dit":
      return "#f97316";
    case "diffusion_unet":
      return "#eab308";
    case "vae":
    case "vision_encoder":
    case "audio_encoder":
    case "projector":
      return "#ec4899";
    case "text_encoder":
    case "embedding":
    case "head":
      return "#8b5cf6";
    default:
      return "#64748b";
  }
}

export const GraphCanvas: React.FC<GraphCanvasProps> = ({
  graph,
  selectedNodeId,
  onSelectNode,
}) => {
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});
  const [zoom, setZoom] = useState<number>(1);

  const toggleExpand = (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setExpandedIds((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const renderNodeCard = (node: GraphNode, depth = 0) => {
    const hasChildren = (node.children?.length ?? 0) > 0;
    const isExpanded = !!expandedIds[node.id];
    const isSelected = selectedNodeId === node.id;
    const accent = kindBadgeColor(node.kind);

    return (
      <div
        key={node.id}
        className={`graph-node ${isSelected ? "selected" : ""}`}
        style={{ borderLeftColor: accent, marginLeft: depth > 0 ? 12 : 0 }}
        onClick={(e) => {
          e.stopPropagation();
          onSelectNode(node);
        }}
      >
        <div className="graph-node-header">
          <div className="graph-node-title-row">
            <span className="kind-pill" style={{ backgroundColor: accent }}>
              {node.kind}
            </span>
            <span className="graph-node-label">{node.label}</span>
            {node.repeat_count > 1 && (
              <span className="repeat-pill">× {node.repeat_count}</span>
            )}
          </div>
          {hasChildren && (
            <button
              type="button"
              className="btn-ghost-sm"
              onClick={(e) => toggleExpand(node.id, e)}
            >
              {isExpanded ? "Collapse ▴" : `Expand (${node.children!.length}) ▾`}
            </button>
          )}
        </div>

        <div className="graph-node-meta">
          <span>Params: {formatParams(node.total_parameters)}</span>
          {node.active_parameters !== node.total_parameters && (
            <span className="active-highlight">
              Active: {formatParams(node.active_parameters)}
            </span>
          )}
          <span>Size: {formatBytes(node.byte_size)}</span>
          {node.attributes &&
            Object.entries(node.attributes).map(([k, v]) => (
              <span key={k} className="attr-chip">
                {k}: {v}
              </span>
            ))}
        </div>

        {hasChildren && isExpanded && (
          <div className="graph-children">
            {node.children!.map((child) => renderNodeCard(child, depth + 1))}
            {node.internal_edges && node.internal_edges.length > 0 && (
              <div className="edge-list">
                <div className="edge-list-title">Internal Dataflow &amp; Skip Connections</div>
                {node.internal_edges.map((edge, idx) => (
                  <div
                    key={`${edge.from}-${edge.to}-${idx}`}
                    className={`edge-pill ${edge.is_residual ? "residual" : ""}`}
                  >
                    <code>{edge.from}</code> → <code>{edge.to}</code>
                    {edge.label && <span className="edge-label">({edge.label})</span>}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="graph-canvas-wrap">
      <div className="canvas-toolbar">
        <div>
          <strong>{graph.matched_rule_name}</strong>
          <span className="muted-tag">
            {graph.is_fallback ? "Fallback Prefix Tree" : `Rule: ${graph.matched_rule_id}`}
          </span>
        </div>
        <div className="zoom-controls">
          <button
            type="button"
            className="btn-ghost-sm"
            onClick={() => setZoom((z) => Math.max(0.6, +(z - 0.1).toFixed(2)))}
          >
            −
          </button>
          <span className="zoom-label">{Math.round(zoom * 100)}%</span>
          <button
            type="button"
            className="btn-ghost-sm"
            onClick={() => setZoom((z) => Math.min(1.5, +(z + 0.1).toFixed(2)))}
          >
            +
          </button>
          <button type="button" className="btn-ghost-sm" onClick={() => setZoom(1)}>
            Reset
          </button>
        </div>
      </div>

      <div className="canvas-viewport">
        <div className="canvas-stage" style={{ transform: `scale(${zoom})` }}>
          {graph.subgraphs.length > 0 && (
            <div className="subgraph-section">
              <div className="section-caption">Auxiliary / Multimodal Subgraphs</div>
              <div className="subgraph-grid">
                {graph.subgraphs.map((sg) => renderNodeCard(sg, 0))}
              </div>
            </div>
          )}

          <div className="backbone-flow">
            {graph.nodes.map((node, idx) => (
              <React.Fragment key={node.id}>
                {renderNodeCard(node, 0)}
                {idx < graph.nodes.length - 1 && (
                  <div className="flow-connector">
                    <div className="flow-line" />
                    <span className="flow-arrow">
                      ▼ {graph.edges[idx]?.label || "hidden_states"}
                    </span>
                  </div>
                )}
              </React.Fragment>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
