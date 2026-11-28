// SPDX-License-Identifier: AGPL-3.0-or-later

import type { InspectBundle, MemoryEstimate } from "../types/modelviz";

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export async function pickLocalPath(directory: boolean): Promise<string | null> {
  if (!isTauriRuntime()) {
    return null;
  }
  const { open } = await import("@tauri-apps/plugin-dialog");
  const selected = await open({
    directory,
    multiple: false,
    filters: directory
      ? undefined
      : [
          {
            name: "ML Models (.gguf, .safetensors, index.json)",
            extensions: ["gguf", "safetensors", "json"],
          },
        ],
  });
  return typeof selected === "string" ? selected : null;
}

export async function inspectLocalModel(path: string): Promise<InspectBundle> {
  if (isTauriRuntime()) {
    const { invoke } = await import("@tauri-apps/api/core");
    return invoke<InspectBundle>("open_local_model", { path });
  }
  const resp = await fetch("/api/inspect", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target: path, mode: "local" }),
  });
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.error || `HTTP ${resp.status}`);
  }
  return data as InspectBundle;
}

export async function inspectHfRepo(
  repoOrUrl: string,
  hfToken?: string
): Promise<InspectBundle> {
  if (isTauriRuntime()) {
    const { invoke } = await import("@tauri-apps/api/core");
    return invoke<InspectBundle>("open_hf_repo", {
      repoOrUrl,
      hfToken: hfToken || null,
    });
  }
  const resp = await fetch("/api/inspect", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target: repoOrUrl, mode: "hf", hfToken }),
  });
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.error || `HTTP ${resp.status}`);
  }
  return data as InspectBundle;
}

export async function estimateMemoryNative(
  contextLength: number,
  batchSize: number,
  kvCacheDtype: string,
  stateDtype: string
): Promise<MemoryEstimate | null> {
  if (!isTauriRuntime()) {
    return null;
  }
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<MemoryEstimate>("estimate_memory", {
    contextLength,
    batchSize,
    kvCacheDtype,
    stateDtype,
  });
}

// Built-in offline showcase fixture so users can explore collapsible hybrid graphs,
// active vs. total MoE params, treemaps, and KV/SSM memory sliders immediately.
export const DEMO_NEMOTRON_H: InspectBundle = {
  model: {
    format: "hf_remote_safetensors",
    format_version: 1,
    source: "nvidia/Nemotron-H-Hybrid-Demo@main",
    io_backend: "demo-fixture",
    architecture: "nemotron_h",
    model_name: "Nemotron-H Hybrid (Mamba-2 / MoE / Attention)",
    summary: {
      tensor_count: 6,
      shard_count: 2,
      metadata_kv_count: 1,
      total_parameters: 12_845_056_000,
      total_weight_bytes: 25_690_112_000,
      header_bytes_parsed: 18_432,
      network_requests: 6,
      network_bytes_fetched: 24_576,
      has_config_json: true,
      config_had_nonstandard_json: true,
    },
    dtype_distribution: {
      BF16: {
        tensor_count: 5,
        parameter_count: 12_844_531_712,
        byte_size: 25_689_063_424,
      },
      F32: {
        tensor_count: 1,
        parameter_count: 524_288,
        byte_size: 2_097_152,
      },
    },
    shards: [
      {
        name: "model-00001-of-00002.safetensors",
        header_bytes: 9216,
        total_file_bytes: 12_845_056_000,
        tensor_count: 3,
      },
      {
        name: "model-00002-of-00002.safetensors",
        header_bytes: 9216,
        total_file_bytes: 12_845_056_000,
        tensor_count: 3,
      },
    ],
    metadata: { "__metadata__.format": "pt" },
    config: {
      model_type: "nemotron_h",
      hidden_size: 4096,
      hybrid_override_pattern: "MEMEM*EM",
      num_attention_heads: 32,
      num_key_value_heads: 8,
      head_dim: 128,
      n_routed_experts: 128,
      num_experts_per_tok: 6,
      n_shared_experts: 1,
      ssm_state_size: 128,
      conv_kernel: 4,
      mamba_num_heads: 128,
      mamba_head_dim: 64,
      time_step_limit: [0.0, "Infinity"],
    },
    tensors: [
      {
        name: "backbone.embeddings.weight",
        dtype: "BF16",
        shard: "model-00001-of-00002.safetensors",
        shape: [131072, 4096],
        parameters: 536_870_912,
        data_offset: 9216,
        byte_size: 1_073_741_824,
        bits_per_weight: 16,
      },
      {
        name: "backbone.layers.0.mixer.in_proj.weight",
        dtype: "BF16",
        shard: "model-00001-of-00002.safetensors",
        shape: [16768, 4096],
        parameters: 68_681_728,
        data_offset: 1_073_751_040,
        byte_size: 137_363_456,
        bits_per_weight: 16,
      },
      {
        name: "backbone.layers.1.mixer.experts.0.up_proj.weight",
        dtype: "BF16",
        shard: "model-00001-of-00002.safetensors",
        shape: [128, 4096, 1536],
        parameters: 10_737_418_240,
        data_offset: 1_211_114_496,
        byte_size: 21_474_836_480,
        bits_per_weight: 16,
      },
      {
        name: "backbone.layers.1.mixer.gate.e_score_correction_bias",
        dtype: "F32",
        shard: "model-00002-of-00002.safetensors",
        shape: [128],
        parameters: 524_288,
        data_offset: 9216,
        byte_size: 2_097_152,
        bits_per_weight: 32,
      },
      {
        name: "backbone.layers.5.mixer.q_proj.weight",
        dtype: "BF16",
        shard: "model-00002-of-00002.safetensors",
        shape: [4096, 4096],
        parameters: 964_689_920,
        data_offset: 2_106_368,
        byte_size: 1_929_379_840,
        bits_per_weight: 16,
      },
      {
        name: "lm_head.weight",
        dtype: "BF16",
        shard: "model-00002-of-00002.safetensors",
        shape: [131072, 4096],
        parameters: 536_870_912,
        data_offset: 1_931_486_208,
        byte_size: 1_073_741_824,
        bits_per_weight: 16,
      },
    ],
  },
  graph: {
    matched_rule_id: "hybrid_nemotron_h",
    matched_rule_name: "NemotronH Hybrid (Mamba-2 / MoE / Attention / MTP)",
    architecture_family: "hybrid",
    is_fallback: false,
    total_parameters: 12_845_056_000,
    active_parameters: 2_611_482_624,
    total_weight_bytes: 25_690_112_000,
    hyperparams: {
      num_layers: 8,
      hidden_size: 4096,
      vocab_size: 131072,
      attention_layer_count: 1,
      num_attention_heads: 32,
      num_kv_heads: 8,
      head_dim: 128,
      sliding_window: 0,
      is_mla: false,
      kv_lora_rank: 0,
      is_moe: true,
      num_routed_experts: 128,
      num_active_experts: 6,
      num_shared_experts: 1,
      has_aux_free_bias: true,
      mamba_layer_count: 4,
      deltanet_layer_count: 0,
      ssm_n_heads: 128,
      ssm_head_dim: 64,
      ssm_inner_size: 8192,
      ssm_state_size: 128,
      ssm_conv_kernel: 4,
      ssm_n_groups: 8,
      has_vision_encoder: false,
      has_audio_encoder: false,
      has_projector: false,
    },
    nodes: [
      {
        id: "embedding",
        label: "Token Embedding",
        op: "embedding",
        kind: "embedding",
        role: "Maps input token IDs to dense hidden representations",
        repeat_count: 1,
        total_parameters: 536_870_912,
        active_parameters: 536_870_912,
        byte_size: 1_073_741_824,
      },
      {
        id: "layer_group_0",
        label: "4x Mamba-2 SSM Layer (M)",
        op: "layer_group",
        kind: "mamba2",
        role: "Interleaved Mamba-2 State Space Duality layers (constant recurrent state)",
        repeat_count: 4,
        layer_start: 0,
        layer_end: 7,
        total_parameters: 274_726_912,
        active_parameters: 274_726_912,
        byte_size: 549_453_824,
        attributes: { ssm_state_size: "128", conv_kernel: "4" },
        children: [
          {
            id: "layer_group_0.norm",
            label: "RMSNorm",
            op: "rmsnorm",
            kind: "mamba2",
            role: "Pre-mixer normalization",
            repeat_count: 1,
            total_parameters: 16_384,
            active_parameters: 16_384,
            byte_size: 32_768,
          },
          {
            id: "layer_group_0.in_proj",
            label: "in_proj (Split z | [x, B, C] | dt)",
            op: "linear_split",
            kind: "mamba2",
            role: "Projects residual into gate z, conv stream [x, B, C], and step dt",
            repeat_count: 1,
            total_parameters: 68_681_728,
            active_parameters: 68_681_728,
            byte_size: 137_363_456,
          },
          {
            id: "layer_group_0.conv1d",
            label: "Causal Conv1D + SiLU",
            op: "conv1d",
            kind: "mamba2",
            role: "Depthwise causal 1D convolution over [x, B, C]",
            repeat_count: 1,
            total_parameters: 33_792,
            active_parameters: 33_792,
            byte_size: 67_584,
          },
          {
            id: "layer_group_0.ssd_scan",
            label: "Multi-Head SSD Scan (A_log, dt_bias, D)",
            op: "ssm_scan",
            kind: "mamba2",
            role: "Constant-size recurrent state scan",
            repeat_count: 1,
            total_parameters: 384,
            active_parameters: 384,
            byte_size: 1_536,
          },
          {
            id: "layer_group_0.out_proj",
            label: "Gated RMSNorm + out_proj",
            op: "linear",
            kind: "mamba2",
            role: "Applies SiLU(z) gate and projects back to residual stream",
            repeat_count: 1,
            total_parameters: 33_554_432,
            active_parameters: 33_554_432,
            byte_size: 67_108_864,
          },
        ],
        internal_edges: [
          { from: "norm", to: "in_proj", label: "norm(h)", is_residual: false },
          { from: "in_proj", to: "conv1d", label: "[x, B, C]", is_residual: false },
          { from: "in_proj", to: "ssd_scan", label: "dt", is_residual: false },
          { from: "in_proj", to: "out_proj", label: "gate z", is_residual: false },
          { from: "conv1d", to: "ssd_scan", label: "SiLU(conv)", is_residual: false },
          { from: "ssd_scan", to: "out_proj", label: "y", is_residual: false },
          { from: "input", to: "output", label: "residual skip", is_residual: true },
        ],
      },
      {
        id: "layer_group_1",
        label: "3x Mixture-of-Experts FFN Layer (E)",
        op: "layer_group",
        kind: "moe",
        role: "Sparse MoE layers with top-6 of 128 routed experts + 1 shared expert",
        repeat_count: 3,
        layer_start: 1,
        layer_end: 6,
        total_parameters: 10_737_942_528,
        active_parameters: 503_840_768,
        byte_size: 21_476_933_632,
        attributes: {
          experts: "top-6 of 128",
          shared_experts: "1",
          load_balance: "aux-loss-free (e_score_correction_bias)",
        },
        children: [
          {
            id: "layer_group_1.router",
            label: "Router Gate + Aux-Loss-Free Bias",
            op: "moe_router",
            kind: "moe",
            role: "Computes top-6 routing scores with e_score_correction_bias",
            repeat_count: 1,
            total_parameters: 524_288,
            active_parameters: 524_288,
            byte_size: 2_097_152,
          },
          {
            id: "layer_group_1.routed_experts",
            label: "Top-6 Routed Expert Bank (128 total)",
            op: "moe_experts",
            kind: "moe",
            role: "Sparse routed MLP experts (only 4.7% active per token)",
            repeat_count: 1,
            total_parameters: 10_737_418_240,
            active_parameters: 503_316_480,
            byte_size: 21_474_836_480,
          },
        ],
        internal_edges: [
          { from: "router", to: "routed_experts", label: "top-6 gates", is_residual: false },
          { from: "input", to: "output", label: "residual skip", is_residual: true },
        ],
      },
      {
        id: "layer_group_2",
        label: "1x Global Self-Attention Layer (*)",
        op: "layer_group",
        kind: "attention",
        role: "Full-context GQA attention layer (only layer contributing to KV cache)",
        repeat_count: 1,
        layer_start: 5,
        layer_end: 5,
        total_parameters: 964_689_920,
        active_parameters: 964_689_920,
        byte_size: 1_929_379_840,
        attributes: { attention_type: "GQA", heads: "32 Q / 8 KV" },
      },
      {
        id: "lm_head",
        label: "LM Head (Vocab Projection)",
        op: "linear",
        kind: "head",
        role: "Projects final hidden states to 131,072 vocabulary logits",
        repeat_count: 1,
        total_parameters: 536_870_912,
        active_parameters: 536_870_912,
        byte_size: 1_073_741_824,
      },
    ],
    edges: [
      { from: "embedding", to: "layer_group_0", label: "hidden_states", is_residual: false },
      { from: "layer_group_0", to: "layer_group_1", label: "hidden_states", is_residual: false },
      { from: "layer_group_1", to: "layer_group_2", label: "hidden_states", is_residual: false },
      { from: "layer_group_2", to: "lm_head", label: "logits", is_residual: false },
    ],
    subgraphs: [],
    treemap: {
      name: "Nemotron-H Hybrid",
      prefix: "",
      tensor_count: 6,
      total_parameters: 12_845_056_000,
      byte_size: 25_690_112_000,
      children: [
        {
          name: "backbone.layers.1 (MoE Experts)",
          prefix: "backbone.layers.1",
          tensor_count: 2,
          total_parameters: 10_737_942_528,
          byte_size: 21_476_933_632,
        },
        {
          name: "backbone.layers.5 (Attention)",
          prefix: "backbone.layers.5",
          tensor_count: 1,
          total_parameters: 964_689_920,
          byte_size: 1_929_379_840,
        },
        {
          name: "backbone.embeddings",
          prefix: "backbone.embeddings",
          tensor_count: 1,
          total_parameters: 536_870_912,
          byte_size: 1_073_741_824,
        },
        {
          name: "lm_head",
          prefix: "lm_head",
          tensor_count: 1,
          total_parameters: 536_870_912,
          byte_size: 1_073_741_824,
        },
        {
          name: "backbone.layers.0 (Mamba-2)",
          prefix: "backbone.layers.0",
          tensor_count: 1,
          total_parameters: 68_681_728,
          byte_size: 137_363_456,
        },
      ],
    },
  },
};
