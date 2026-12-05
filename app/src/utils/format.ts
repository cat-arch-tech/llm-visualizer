// SPDX-License-Identifier: AGPL-3.0-or-later

import type { ArchHyperParams, MemoryEstimate } from "../types/modelviz";

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return idx === 0 ? `${Math.round(val)} B` : `${val.toFixed(2)} ${units[idx]}`;
}

export function formatParams(params: number): string {
  if (!Number.isFinite(params) || params <= 0) return "0";
  if (params >= 1e12) return `${(params / 1e12).toFixed(2)}T`;
  if (params >= 1e9) return `${(params / 1e9).toFixed(2)}B`;
  if (params >= 1e6) return `${(params / 1e6).toFixed(2)}M`;
  if (params >= 1e3) return `${(params / 1e3).toFixed(1)}K`;
  return String(Math.round(params));
}

export function formatShape(shape: number[]): string {
  return `[${shape.join(", ")}]`;
}

function cacheBytesPerElem(dtype: string): number {
  switch (dtype.toUpperCase()) {
    case "F32":
      return 4;
    case "F16":
    case "BF16":
      return 2;
    case "FP8":
    case "F8_E4M3":
      return 1;
    case "Q8_0":
      return 34 / 32;
    case "Q4_0":
      return 0.5625;
    default:
      return 2;
  }
}

// Mirrors core/graph/memory_estimator.cpp for instantaneous 60fps UI slider updates.
export function computeMemoryEstimateLocal(
  staticWeightBytes: number,
  hp: ArchHyperParams,
  contextLength: number,
  batchSize: number,
  kvDtype: string,
  stateDtype: string
): MemoryEstimate {
  const kvBpe = cacheBytesPerElem(kvDtype);
  const stBpe = cacheBytesPerElem(stateDtype);
  const b = Math.max(1, batchSize);

  let attnLayers = hp.attention_layer_count;
  if (
    !hp.is_diffusion &&
    attnLayers === 0 &&
    hp.mamba_layer_count === 0 &&
    hp.deltanet_layer_count === 0 &&
    hp.num_attention_heads > 0
  ) {
    attnLayers = hp.num_layers;
  }

  const usesMla = hp.is_mla && hp.kv_lora_rank > 0;
  let kvBytesPerToken = 0;
  let kvCacheBytes = 0;

  if (attnLayers > 0 && contextLength > 0) {
    const effCtx =
      hp.sliding_window > 0 && hp.sliding_window < contextLength
        ? hp.sliding_window
        : contextLength;
    const perLayerElems = usesMla
      ? hp.kv_lora_rank + (hp.qk_rope_head_dim ?? 64)
      : 2 *
        (hp.num_kv_heads || hp.num_attention_heads) *
        (hp.head_dim || Math.floor(hp.hidden_size / Math.max(1, hp.num_attention_heads)));

    kvBytesPerToken = Math.round(b * attnLayers * perLayerElems * kvBpe);
    kvCacheBytes = Math.round(kvBytesPerToken * effCtx);
  }

  let ssmStateBytes = 0;
  let convStateBytes = 0;
  if (hp.mamba_layer_count > 0) {
    const inner = hp.ssm_inner_size || (hp.ssm_n_heads ?? 128) * (hp.ssm_head_dim ?? 64);
    const stateN = hp.ssm_state_size || 128;
    const convK = Math.max(2, hp.ssm_conv_kernel || 4);
    const nGroups = hp.ssm_n_groups || 8;
    ssmStateBytes = Math.round(b * hp.mamba_layer_count * inner * stateN * stBpe);
    convStateBytes += Math.round(
      b * hp.mamba_layer_count * (inner + 2 * nGroups * stateN) * (convK - 1) * stBpe
    );
  }

  let deltanetStateBytes = 0;
  if (hp.deltanet_layer_count > 0) {
    const vHeads = hp.linear_num_v_heads || hp.num_attention_heads || 32;
    const kHeads = hp.linear_num_k_heads || Math.floor(vHeads / 2) || 16;
    const kDim = hp.linear_key_head_dim || 128;
    const vDim = hp.linear_value_head_dim || 128;
    const convK = Math.max(2, hp.linear_conv_kernel || 4);
    deltanetStateBytes = Math.round(b * hp.deltanet_layer_count * vHeads * kDim * vDim * stBpe);
    convStateBytes += Math.round(
      b *
        hp.deltanet_layer_count *
        (2 * kHeads * kDim + vHeads * vDim) *
        (convK - 1) *
        stBpe
    );
  }

  const recurrentStateBytes = ssmStateBytes + convStateBytes + deltanetStateBytes;
  return {
    context_length: contextLength,
    batch_size: b,
    kv_cache_dtype: kvDtype,
    state_dtype: stateDtype,
    static_weight_bytes: staticWeightBytes,
    kv_cache_bytes: kvCacheBytes,
    ssm_state_bytes: ssmStateBytes,
    conv_state_bytes: convStateBytes,
    deltanet_state_bytes: deltanetStateBytes,
    recurrent_state_bytes: recurrentStateBytes,
    total_vram_bytes: staticWeightBytes + kvCacheBytes + recurrentStateBytes,
    kv_bytes_per_token: kvBytesPerToken,
    attention_layers_counted: attnLayers,
    mamba_layers_counted: hp.mamba_layer_count,
    deltanet_layers_counted: hp.deltanet_layer_count,
    uses_mla_kv_compression: usesMla,
  };
}
