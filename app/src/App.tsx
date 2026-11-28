// SPDX-License-Identifier: AGPL-3.0-or-later

import React, { useState } from "react";
import {
  DEMO_NEMOTRON_H,
  inspectHfRepo,
  inspectLocalModel,
  isTauriRuntime,
  pickLocalPath,
} from "./api/modelvizClient";
import type { GraphNode, InspectBundle } from "./types/modelviz";
import { formatBytes, formatParams } from "./utils/format";
import { GraphCanvas } from "./components/GraphCanvas";
import { InspectorDrawer } from "./components/InspectorDrawer";
import { MemoryCalculator } from "./components/MemoryCalculator";
import { WeightExplorer } from "./components/WeightExplorer";

export const App: React.FC = () => {
  const [bundle, setBundle] = useState<InspectBundle>(DEMO_NEMOTRON_H);
  const [theme, setTheme] = useState<"light" | "dark">("light");
  const [activeTab, setActiveTab] = useState<"graph" | "memory" | "explorer">("graph");
  const [selectedNode, setSelectedNode] = useState<GraphNode | null>(
    DEMO_NEMOTRON_H.graph.nodes[1] ?? null
  );
  const [inputTarget, setInputTarget] = useState("");
  const [hfToken, setHfToken] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadLocal = async (path: string) => {
    setLoading(true);
    setError(null);
    try {
      const res = await inspectLocalModel(path);
      setBundle(res);
      setSelectedNode(res.graph.nodes[0] ?? null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  const loadHf = async (repo: string) => {
    setLoading(true);
    setError(null);
    try {
      const res = await inspectHfRepo(repo, hfToken || undefined);
      setBundle(res);
      setSelectedNode(res.graph.nodes[0] ?? null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  const handleOpenDialog = async (dir: boolean) => {
    const p = await pickLocalPath(dir);
    if (p) {
      setInputTarget(p);
      await loadLocal(p);
    }
  };

  const { model, graph } = bundle;

  return (
    <div className="app-shell" data-theme={theme}>
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">MV</span>
          <div>
            <h1>ModelViz</h1>
            <span className="brand-sub">
              Local-First ML Visualizer · {isTauriRuntime() ? "Tauri v2 Native FFI" : "Web/CLI Dev Bridge"}
            </span>
          </div>
        </div>

        <div className="open-bar">
          {isTauriRuntime() && (
            <>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => handleOpenDialog(false)}
                disabled={loading}
              >
                Open File
              </button>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => handleOpenDialog(true)}
                disabled={loading}
              >
                Open Folder
              </button>
            </>
          )}
          <input
            type="text"
            className="target-input"
            placeholder="Local .gguf / .safetensors path OR Hugging Face owner/repo[@rev]"
            value={inputTarget}
            onChange={(e) => setInputTarget(e.target.value)}
          />
          <input
            type="password"
            className="token-input"
            placeholder="HF_TOKEN (optional)"
            value={hfToken}
            onChange={(e) => setHfToken(e.target.value)}
          />
          <button
            type="button"
            className="btn-primary"
            disabled={loading || !inputTarget.trim()}
            onClick={() => loadLocal(inputTarget.trim())}
          >
            Inspect Local
          </button>
          <button
            type="button"
            className="btn-accent"
            disabled={loading || !inputTarget.trim()}
            onClick={() => loadHf(inputTarget.trim())}
          >
            Inspect HF (Range)
          </button>
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
          >
            Theme: {theme === "light" ? "Light" : "Dark"}
          </button>
        </div>
      </header>

      {error && (
        <div className="error-banner">
          <strong>Inspection Error:</strong> {error}
          <button type="button" className="btn-ghost-sm" onClick={() => setError(null)}>
            ✕
          </button>
        </div>
      )}

      <div className="summary-strip">
        <div className="strip-item">
          <span className="strip-label">Model</span>
          <strong>{model.model_name || model.source}</strong>
        </div>
        <div className="strip-item">
          <span className="strip-label">Architecture</span>
          <strong>{model.architecture || graph.architecture_family}</strong>
        </div>
        <div className="strip-item">
          <span className="strip-label">Total Params</span>
          <strong>{formatParams(graph.total_parameters)}</strong>
        </div>
        <div className="strip-item">
          <span className="strip-label">Active / Token</span>
          <strong className="active-highlight">{formatParams(graph.active_parameters)}</strong>
        </div>
        <div className="strip-item">
          <span className="strip-label">Static Weights</span>
          <strong>{formatBytes(model.summary.total_weight_bytes)}</strong>
        </div>
        <div className="strip-item">
          <span className="strip-label">Header Read</span>
          <strong>
            {formatBytes(model.summary.header_bytes_parsed)}
            {model.summary.network_requests > 0
              ? ` (${model.summary.network_requests} Range reqs)`
              : " (zero-copy)"}
          </strong>
        </div>
      </div>

      <nav className="nav-tabs">
        <button
          type="button"
          className={`nav-tab ${activeTab === "graph" ? "active" : ""}`}
          onClick={() => setActiveTab("graph")}
        >
          Architecture Graph
        </button>
        <button
          type="button"
          className={`nav-tab ${activeTab === "memory" ? "active" : ""}`}
          onClick={() => setActiveTab("memory")}
        >
          Memory &amp; State Calculator
        </button>
        <button
          type="button"
          className={`nav-tab ${activeTab === "explorer" ? "active" : ""}`}
          onClick={() => setActiveTab("explorer")}
        >
          Weight &amp; Metadata Explorer
        </button>
      </nav>

      <main className="main-workspace">
        {activeTab === "graph" && (
          <div className="graph-split">
            <GraphCanvas
              graph={graph}
              selectedNodeId={selectedNode?.id ?? null}
              onSelectNode={setSelectedNode}
            />
            <InspectorDrawer node={selectedNode} onClose={() => setSelectedNode(null)} />
          </div>
        )}
        {activeTab === "memory" && <MemoryCalculator graph={graph} />}
        {activeTab === "explorer" && (
          <WeightExplorer model={model} treemap={graph.treemap} />
        )}
      </main>
    </div>
  );
};
