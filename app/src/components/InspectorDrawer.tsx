// SPDX-License-Identifier: AGPL-3.0-or-later

import React from "react";
import type { GraphNode } from "../types/modelviz";
import { formatBytes, formatParams, formatShape } from "../utils/format";

interface InspectorDrawerProps {
  node: GraphNode | null;
  onClose: () => void;
}

export const InspectorDrawer: React.FC<InspectorDrawerProps> = ({ node, onClose }) => {
  if (!node) {
    return (
      <aside className="inspector-drawer empty">
        <h3>Inspector</h3>
        <p className="muted">
          Click any layer group, sub-node, or subgraph in the architecture canvas to inspect
          its mathematical role, parameter counts, shapes, and quantization dtypes.
        </p>
      </aside>
    );
  }

  const activeRatio =
    node.total_parameters > 0
      ? ((node.active_parameters / node.total_parameters) * 100).toFixed(1)
      : "100.0";

  return (
    <aside className="inspector-drawer">
      <div className="inspector-header">
        <div>
          <div className="inspector-kicker">{node.op.toUpperCase()}</div>
          <h3>{node.label}</h3>
        </div>
        <button type="button" className="btn-ghost-sm" onClick={onClose}>
          ✕
        </button>
      </div>

      <p className="inspector-role">{node.role}</p>

      <div className="kpi-grid-2">
        <div className="kpi-card">
          <div className="kpi-label">Total Params</div>
          <div className="kpi-val">{formatParams(node.total_parameters)}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Active / Token</div>
          <div className="kpi-val">
            {formatParams(node.active_parameters)} <small>({activeRatio}%)</small>
          </div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Static Weight Size</div>
          <div className="kpi-val">{formatBytes(node.byte_size)}</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Repeat / Layers</div>
          <div className="kpi-val">
            × {node.repeat_count}
            {node.layer_start !== undefined && node.layer_start >= 0
              ? ` (L${node.layer_start}–L${node.layer_end})`
              : ""}
          </div>
        </div>
      </div>

      {node.attributes && Object.keys(node.attributes).length > 0 && (
        <div className="inspector-section">
          <h4>Architecture Attributes</h4>
          <dl className="kv-list">
            {Object.entries(node.attributes).map(([k, v]) => (
              <div key={k} className="kv-row">
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}

      {node.tensors && node.tensors.length > 0 && (
        <div className="inspector-section">
          <h4>Attached Tensors ({node.tensors.length})</h4>
          <div className="tensor-mini-list">
            {node.tensors.slice(0, 100).map((t) => (
              <div key={`${t.tensor_index}-${t.name}`} className="tensor-mini-row">
                <div className="tensor-mini-name" title={t.name}>
                  {t.name}
                </div>
                <div className="tensor-mini-meta">
                  <span className="dtype-badge">{t.dtype}</span>
                  <code>{formatShape(t.shape)}</code>
                  <span>{formatBytes(t.byte_size)}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </aside>
  );
};
