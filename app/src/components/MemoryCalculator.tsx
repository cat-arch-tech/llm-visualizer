// SPDX-License-Identifier: AGPL-3.0-or-later

import React, { useEffect, useState } from "react";
import type { ArchitectureGraph, MemoryEstimate } from "../types/modelviz";
import { computeMemoryEstimateLocal, formatBytes } from "../utils/format";
import { estimateMemoryNative } from "../api/modelvizClient";

interface MemoryCalculatorProps {
  graph: ArchitectureGraph;
}

// Logarithmic slider from 2^10 (1K) to 2^20 (1M) tokens
const MIN_EXP = 10;
const MAX_EXP = 20;

export const MemoryCalculator: React.FC<MemoryCalculatorProps> = ({ graph }) => {
  const [ctxExp, setCtxExp] = useState<number>(15); // 32K default
  const [batchSize, setBatchSize] = useState<number>(1);
  const [kvDtype, setKvDtype] = useState<string>("F16");
  const [stateDtype, setStateDtype] = useState<string>("F32");
  const [nativeEst, setNativeEst] = useState<MemoryEstimate | null>(null);

  const contextLength = Math.round(Math.pow(2, ctxExp));

  const localEst = computeMemoryEstimateLocal(
    graph.total_weight_bytes,
    graph.hyperparams,
    contextLength,
    batchSize,
    kvDtype,
    stateDtype
  );

  useEffect(() => {
    let cancelled = false;
    estimateMemoryNative(contextLength, batchSize, kvDtype, stateDtype)
      .then((res) => {
        if (!cancelled && res) setNativeEst(res);
      })
      .catch(() => {
        if (!cancelled) setNativeEst(null);
      });
    return () => {
      cancelled = true;
    };
  }, [contextLength, batchSize, kvDtype, stateDtype, graph.total_weight_bytes]);

  const est = nativeEst ?? localEst;
  const total = Math.max(1, est.total_vram_bytes);
  const weightPct = (est.static_weight_bytes / total) * 100;
  const kvPct = (est.kv_cache_bytes / total) * 100;
  const recPct = (est.recurrent_state_bytes / total) * 100;

  return (
    <section className="memory-panel">
      <div className="panel-header">
        <div>
          <h3>Interactive Memory &amp; State Calculator</h3>
          <p className="muted">
            KV-cache counts <strong>only attention layers</strong> ({est.attention_layers_counted});
            Mamba-2 ({est.mamba_layers_counted}) and DeltaNet ({est.deltanet_layers_counted})
            layers use constant-size recurrent state independent of context length.
          </p>
        </div>
        <div className="total-vram-badge">
          <span>Total Est. VRAM</span>
          <strong>{formatBytes(est.total_vram_bytes)}</strong>
        </div>
      </div>

      <div className="memory-controls">
        <label className="slider-control">
          <span>
            Context Length: <strong>{contextLength.toLocaleString()} tokens</strong>
          </span>
          <input
            type="range"
            min={MIN_EXP}
            max={MAX_EXP}
            step={0.25}
            value={ctxExp}
            onChange={(e) => setCtxExp(Number(e.target.value))}
          />
          <div className="slider-ticks">
            <span>1K</span>
            <span>8K</span>
            <span>32K</span>
            <span>128K</span>
            <span>512K</span>
            <span>1M</span>
          </div>
        </label>

        <label className="select-control">
          <span>Batch Size</span>
          <input
            type="number"
            min={1}
            max={256}
            value={batchSize}
            onChange={(e) => setBatchSize(Math.max(1, Number(e.target.value) || 1))}
          />
        </label>

        <label className="select-control">
          <span>KV-Cache Dtype</span>
          <select value={kvDtype} onChange={(e) => setKvDtype(e.target.value)}>
            <option value="F16">F16 (2 B/elem)</option>
            <option value="BF16">BF16 (2 B/elem)</option>
            <option value="FP8">FP8 / E4M3 (1 B/elem)</option>
            <option value="Q8_0">Q8_0 (1 B/elem)</option>
            <option value="Q4_0">Q4_0 (0.56 B/elem)</option>
            <option value="F32">F32 (4 B/elem)</option>
          </select>
        </label>

        <label className="select-control">
          <span>SSM/Conv State Dtype</span>
          <select value={stateDtype} onChange={(e) => setStateDtype(e.target.value)}>
            <option value="F32">F32 (4 B/elem)</option>
            <option value="BF16">BF16 (2 B/elem)</option>
            <option value="F16">F16 (2 B/elem)</option>
          </select>
        </label>
      </div>

      <div className="stacked-bar" aria-label="VRAM breakdown">
        <div
          className="bar-seg weights"
          style={{ width: `${weightPct}%` }}
          title={`Static Weights: ${formatBytes(est.static_weight_bytes)}`}
        />
        <div
          className="bar-seg kv"
          style={{ width: `${kvPct}%` }}
          title={`KV-Cache: ${formatBytes(est.kv_cache_bytes)}`}
        />
        <div
          className="bar-seg recurrent"
          style={{ width: `${recPct}%` }}
          title={`Recurrent State: ${formatBytes(est.recurrent_state_bytes)}`}
        />
      </div>

      <div className="memory-kpis">
        <div className="mem-card">
          <span className="dot weights" />
          <div>
            <div className="kpi-label">Static Weights</div>
            <div className="kpi-val">{formatBytes(est.static_weight_bytes)}</div>
            <div className="kpi-sub">{weightPct.toFixed(1)}% of total</div>
          </div>
        </div>
        <div className="mem-card">
          <span className="dot kv" />
          <div>
            <div className="kpi-label">
              Dynamic KV-Cache {est.uses_mla_kv_compression ? "(MLA Compressed)" : ""}
            </div>
            <div className="kpi-val">{formatBytes(est.kv_cache_bytes)}</div>
            <div className="kpi-sub">
              {formatBytes(est.kv_bytes_per_token)}/token × {est.attention_layers_counted} attn
              layers
            </div>
          </div>
        </div>
        <div className="mem-card">
          <span className="dot recurrent" />
          <div>
            <div className="kpi-label">Constant Recurrent State</div>
            <div className="kpi-val">{formatBytes(est.recurrent_state_bytes)}</div>
            <div className="kpi-sub">
              SSM: {formatBytes(est.ssm_state_bytes)} · Conv: {formatBytes(est.conv_state_bytes)} ·
              DeltaNet: {formatBytes(est.deltanet_state_bytes)}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
