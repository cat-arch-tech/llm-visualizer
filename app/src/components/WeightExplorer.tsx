// SPDX-License-Identifier: AGPL-3.0-or-later

import React, { useMemo, useState } from "react";
import type { ModelReport, TreemapNode } from "../types/modelviz";
import { formatBytes, formatParams, formatShape } from "../utils/format";

interface WeightExplorerProps {
  model: ModelReport;
  treemap: TreemapNode;
}

const TILE_PALETTE = [
  "#4f46e5",
  "#0891b2",
  "#059669",
  "#d97706",
  "#db2777",
  "#7c3aed",
  "#2563eb",
  "#0d9488",
];

export const WeightExplorer: React.FC<WeightExplorerProps> = ({ model, treemap }) => {
  const [subTab, setSubTab] = useState<"treemap" | "tensors" | "metadata">("treemap");
  const [treemapPath, setTreemapPath] = useState<TreemapNode[]>([treemap]);
  const [search, setSearch] = useState("");
  const [dtypeFilter, setDtypeFilter] = useState("ALL");

  // Reset drill-down stack if root treemap changes (new model loaded)
  const currentTree =
    treemapPath[0]?.name === treemap.name ? treemapPath[treemapPath.length - 1] : treemap;

  const activeTiles = currentTree.children && currentTree.children.length > 0
    ? currentTree.children
    : [currentTree];

  const totalTileBytes = Math.max(
    1,
    activeTiles.reduce((acc, c) => acc + c.byte_size, 0)
  );

  const dtypes = useMemo(
    () => ["ALL", ...Object.keys(model.dtype_distribution).sort()],
    [model.dtype_distribution]
  );

  const filteredTensors = useMemo(() => {
    const q = search.trim().toLowerCase();
    return model.tensors.filter((t) => {
      if (dtypeFilter !== "ALL" && t.dtype !== dtypeFilter) return false;
      if (q && !t.name.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [model.tensors, search, dtypeFilter]);

  return (
    <section className="explorer-panel">
      <div className="subtab-bar">
        <button
          type="button"
          className={`subtab ${subTab === "treemap" ? "active" : ""}`}
          onClick={() => setSubTab("treemap")}
        >
          Parameter Treemap
        </button>
        <button
          type="button"
          className={`subtab ${subTab === "tensors" ? "active" : ""}`}
          onClick={() => setSubTab("tensors")}
        >
          Tensor Table ({model.tensors.length})
        </button>
        <button
          type="button"
          className={`subtab ${subTab === "metadata" ? "active" : ""}`}
          onClick={() => setSubTab("metadata")}
        >
          Metadata &amp; config.json
        </button>
      </div>

      {subTab === "treemap" && (
        <div className="treemap-wrap">
          <div className="breadcrumbs">
            {(treemapPath[0]?.name === treemap.name ? treemapPath : [treemap]).map(
              (crumb, idx) => (
                <React.Fragment key={`${crumb.prefix}-${idx}`}>
                  {idx > 0 && <span className="crumb-sep">/</span>}
                  <button
                    type="button"
                    className="crumb-btn"
                    onClick={() => setTreemapPath((prev) => prev.slice(0, idx + 1))}
                  >
                    {crumb.name || "root"}
                  </button>
                </React.Fragment>
              )
            )}
          </div>

          <div className="treemap-grid">
            {activeTiles.map((tile, idx) => {
              const pct = (tile.byte_size / totalTileBytes) * 100;
              const canDrill = (tile.children?.length ?? 0) > 0;
              return (
                <button
                  key={`${tile.prefix}-${tile.name}`}
                  type="button"
                  className="treemap-tile"
                  style={{
                    flexGrow: Math.max(1, Math.round(pct * 10)),
                    flexBasis: `${Math.max(14, Math.min(48, pct))}%`,
                    backgroundColor: TILE_PALETTE[idx % TILE_PALETTE.length],
                  }}
                  onClick={() => {
                    if (canDrill) {
                      setTreemapPath((prev) => [
                        ...(prev[0]?.name === treemap.name ? prev : [treemap]),
                        tile,
                      ]);
                    }
                  }}
                >
                  <div className="tile-name">{tile.name}</div>
                  <div className="tile-stats">
                    {formatBytes(tile.byte_size)} ({pct.toFixed(1)}%)
                  </div>
                  <div className="tile-sub">
                    {formatParams(tile.total_parameters)} params · {tile.tensor_count} tensors
                    {canDrill ? " · click to drill in →" : ""}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {subTab === "tensors" && (
        <div className="tensor-table-wrap">
          <div className="table-filters">
            <input
              type="search"
              placeholder="Search tensor name (e.g. q_proj, A_log, experts, conv1d)..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            <select value={dtypeFilter} onChange={(e) => setDtypeFilter(e.target.value)}>
              {dtypes.map((d) => (
                <option key={d} value={d}>
                  {d === "ALL" ? "All Dtypes" : d}
                </option>
              ))}
            </select>
            <span className="muted">
              Showing {Math.min(200, filteredTensors.length)} of {filteredTensors.length}
            </span>
          </div>

          <div className="table-scroll">
            <table className="tensor-table">
              <thead>
                <tr>
                  <th>Tensor Name</th>
                  <th>Dtype</th>
                  <th>Shape</th>
                  <th>Params</th>
                  <th>Size</th>
                  <th>BPW</th>
                </tr>
              </thead>
              <tbody>
                {filteredTensors.slice(0, 200).map((t) => (
                  <tr key={`${t.shard ?? ""}-${t.name}`}>
                    <td className="mono-cell">{t.name}</td>
                    <td>
                      <span className="dtype-badge">{t.dtype}</span>
                    </td>
                    <td className="mono-cell">{formatShape(t.shape)}</td>
                    <td>{formatParams(t.parameters)}</td>
                    <td>{formatBytes(t.byte_size)}</td>
                    <td>{t.bits_per_weight.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {subTab === "metadata" && (
        <div className="metadata-split">
          <div className="meta-box">
            <h4>GGUF / SafeTensors Metadata ({Object.keys(model.metadata).length})</h4>
            <pre className="json-pre">{JSON.stringify(model.metadata, null, 2)}</pre>
          </div>
          <div className="meta-box">
            <h4>
              Sanitized config.json{" "}
              {model.summary.config_had_nonstandard_json && (
                <span className="attr-chip">Infinity/NaN sanitized</span>
              )}
            </h4>
            <pre className="json-pre">
              {model.config
                ? JSON.stringify(model.config, null, 2)
                : "// No config.json attached for this model."}
            </pre>
          </div>
        </div>
      )}
    </section>
  );
};
