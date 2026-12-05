// SPDX-License-Identifier: AGPL-3.0-or-later

export interface TensorEntry {
  name: string;
  dtype: string;
  shard?: string;
  shape: number[];
  parameters: number;
  data_offset: number;
  byte_size: number;
  bits_per_weight: number;
}

export interface ShardEntry {
  name: string;
  header_bytes: number;
  total_file_bytes: number;
  tensor_count: number;
}

export interface DtypeBucket {
  tensor_count: number;
  parameter_count: number;
  byte_size: number;
}

export interface ModelReport {
  format: string;
  format_version: number;
  source: string;
  io_backend: string;
  architecture: string;
  model_name: string;
  summary: {
    tensor_count: number;
    shard_count: number;
    metadata_kv_count: number;
    total_parameters: number;
    total_weight_bytes: number;
    header_bytes_parsed: number;
    network_requests: number;
    network_bytes_fetched: number;
    has_config_json: boolean;
    config_had_nonstandard_json: boolean;
  };
  dtype_distribution: Record<string, DtypeBucket>;
  shards: ShardEntry[];
  metadata: Record<string, unknown>;
  config?: Record<string, unknown>;
  tensors: TensorEntry[];
}

export interface ArchHyperParams {
  num_layers: number;
  hidden_size: number;
  vocab_size: number;
  attention_layer_count: number;
  num_attention_heads: number;
  num_kv_heads: number;
  head_dim: number;
  sliding_window: number;
  is_mla: boolean;
  kv_lora_rank: number;
  qk_rope_head_dim?: number;
  is_moe: boolean;
  num_routed_experts: number;
  num_active_experts: number;
  num_shared_experts: number;
  has_aux_free_bias: boolean;
  mamba_layer_count: number;
  deltanet_layer_count: number;
  ssm_n_heads?: number;
  ssm_head_dim?: number;
  ssm_inner_size?: number;
  ssm_state_size?: number;
  ssm_conv_kernel?: number;
  ssm_n_groups?: number;
  linear_num_k_heads?: number;
  linear_num_v_heads?: number;
  linear_key_head_dim?: number;
  linear_value_head_dim?: number;
  linear_conv_kernel?: number;
  has_vision_encoder: boolean;
  has_audio_encoder: boolean;
  has_projector: boolean;
  is_diffusion?: boolean;
  diffusion_double_layers?: number;
  diffusion_single_layers?: number;
  has_vae?: boolean;
  has_text_encoder?: boolean;
}

export interface GraphEdge {
  from: string;
  to: string;
  label: string;
  is_residual: boolean;
}

export interface GraphTensorRef {
  tensor_index: number;
  name: string;
  dtype: string;
  shape: number[];
  parameters: number;
  byte_size: number;
}

export interface GraphNode {
  id: string;
  label: string;
  op: string;
  kind: string;
  role: string;
  repeat_count: number;
  layer_start?: number;
  layer_end?: number;
  total_parameters: number;
  active_parameters: number;
  byte_size: number;
  attributes?: Record<string, string>;
  tensors?: GraphTensorRef[];
  children?: GraphNode[];
  internal_edges?: GraphEdge[];
}

export interface TreemapNode {
  name: string;
  prefix: string;
  tensor_count: number;
  total_parameters: number;
  byte_size: number;
  children?: TreemapNode[];
}

export interface ArchitectureGraph {
  matched_rule_id: string;
  matched_rule_name: string;
  architecture_family: string;
  is_fallback: boolean;
  total_parameters: number;
  active_parameters: number;
  total_weight_bytes: number;
  hyperparams: ArchHyperParams;
  nodes: GraphNode[];
  edges: GraphEdge[];
  subgraphs: GraphNode[];
  treemap: TreemapNode;
}

export interface MemoryEstimate {
  context_length: number;
  batch_size: number;
  kv_cache_dtype: string;
  state_dtype: string;
  static_weight_bytes: number;
  kv_cache_bytes: number;
  ssm_state_bytes: number;
  conv_state_bytes: number;
  deltanet_state_bytes: number;
  recurrent_state_bytes: number;
  total_vram_bytes: number;
  kv_bytes_per_token: number;
  attention_layers_counted: number;
  mamba_layers_counted: number;
  deltanet_layers_counted: number;
  uses_mla_kv_compression: boolean;
}

export interface InspectBundle {
  model: ModelReport;
  graph: ArchitectureGraph;
}
