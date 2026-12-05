/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* ModelViz Static Demo — Zero Dependencies, Zero Telemetry, Strict CSP & XSS-Safe DOM */

(function () {
  'use strict';

  var KV_BYTES_PER_ELEM = {
    F16: 2.0,
    BF16: 2.0,
    FP8: 1.0,
    Q8_0: 34.0 / 32.0,
    Q4_0: 18.0 / 32.0,
    F32: 4.0
  };

  var PRESETS = {
    qwen35: {
      name: 'Qwen3.5 Hybrid (3×DeltaNet + 1×Attn)',
      rule: 'hybrid_qwen3_5.json',
      format: 'SafeTensors (Sharded) · 412 KB header',
      params: '27.0B Total / 27.0B Active',
      layers: '48 Layers (36 Gated DeltaNet + 12 Gated Attn)',
      weightBytes: 54.0 * 1e9,
      isDiffusion: false,
      attnLayers: 12,
      kvHeads: 8,
      headDim: 128,
      mlaLatentDim: 0,
      recurrentStatePerBatch: 36 * (32 * 128 * 128 + 4096 * 3) * 4,
      formulaKey: 'qwen35',
      note: 'Only 12 Gated Attention layers allocate KV-cache (75% reduction); 36 DeltaNet layers stay constant-size.',
      nodes: [
        {
          id: 'embed',
          title: 'Token Embeddings',
          sub: 'model.embed_tokens.weight · BF16',
          tag: 'Embed',
          tagClass: '',
          desc: 'Vocabulary projection mapping input token IDs into hidden dimension 5120.',
          meta: [
            { k: 'Shape', v: '[151936, 5120]' },
            { k: 'Dtype', v: 'BF16' },
            { k: 'Params', v: '777.9M' }
          ]
        },
        {
          id: 'macro_deltanet',
          title: 'Gated DeltaNet Block (× 3 per cycle)',
          sub: '36 layers total · Linear-time recurrent state',
          tag: 'DeltaNet ×36',
          tagClass: 'node-tag-ssm',
          desc: 'Linear-attention Gated DeltaNet layers with short Conv1D, Q/K/V/beta/alpha projections, and constant-memory state matrix per batch item.',
          meta: [
            { k: 'State / Layer', v: '2.05 MB (fixed)' },
            { k: 'KV-Cache', v: '0 B (linear)' },
            { k: 'Sub-branches', v: 'Conv1D + Delta Rule + SwiGLU' }
          ]
        },
        {
          id: 'macro_attn',
          title: 'Gated Attention Block (× 1 per cycle)',
          sub: '12 layers total · GQA (8 KV heads, d=128)',
          tag: 'GQA Attn ×12',
          tagClass: 'node-tag-attn',
          desc: 'Full softmax Grouped-Query Attention with output gating, interleaving every 4th layer to preserve sharp long-context retrieval.',
          meta: [
            { k: 'KV Heads', v: '8 (head_dim 128)' },
            { k: 'Cycles', v: '12 macro-cycles (3:1)' },
            { k: 'Sub-branches', v: 'QKV + Gate + RoPE + SwiGLU' }
          ]
        },
        {
          id: 'lm_head',
          title: 'RMSNorm + LM Head',
          sub: 'model.norm + lm_head.weight · BF16',
          tag: 'Output',
          tagClass: '',
          desc: 'Final RMS normalization and vocabulary output projection.',
          meta: [
            { k: 'Shape', v: '[151936, 5120]' },
            { k: 'Dtype', v: 'BF16' },
            { k: 'Params', v: '777.9M' }
          ]
        }
      ]
    },

    flux1: {
      name: 'Flux.1 MMDiT (Diffusers Pipeline)',
      rule: 'diffusion_mmdit.json',
      format: 'Diffusers model_index.json · 684 KB headers',
      params: '11.9B Transformer + 4.9B Text/VAE',
      layers: '19 Double-Stream + 38 Single-Stream Blocks',
      weightBytes: 23.8 * 1e9,
      isDiffusion: true,
      attnLayers: 57,
      kvHeads: 24,
      headDim: 128,
      mlaLatentDim: 0,
      recurrentStatePerBatch: 0,
      formulaKey: 'flux1',
      note: 'Non-autoregressive diffusion backbone: KV-cache is strictly 0 B across all context lengths.',
      nodes: [
        {
          id: 'text_enc',
          title: 'Text Encoders (CLIP-L + T5-XXL)',
          sub: 'text_encoder + text_encoder_2 subgraphs',
          tag: 'Conditioning',
          tagClass: '',
          desc: 'Dual text encoders from model_index.json providing pooled CLIP embeddings and T5-XXL sequence conditioning.',
          meta: [
            { k: 'Components', v: 'CLIP-L + T5-XXL' },
            { k: 'Dtype', v: 'BF16' },
            { k: 'KV-Cache', v: '0 B (encoder)' }
          ]
        },
        {
          id: 'double_stream',
          title: 'MMDiT Double-Stream Blocks (× 19)',
          sub: 'Joint Image + Text parallel QKV streams + AdaLN',
          tag: 'Double-Stream ×19',
          tagClass: 'node-tag-diff',
          desc: 'Separate modulation and projection weights for image latents and text tokens that interact inside joint multi-modal attention.',
          meta: [
            { k: 'Hidden / Heads', v: '3072 / 24 heads' },
            { k: 'Branches', v: 'img_attn || txt_attn + AdaLN' },
            { k: 'Params', v: '~6.1B' }
          ]
        },
        {
          id: 'single_stream',
          title: 'MMDiT Single-Stream Blocks (× 38)',
          sub: 'Unified concatenated Image+Text token stream',
          tag: 'Single-Stream ×38',
          tagClass: 'node-tag-diff',
          desc: 'Fused parallel attention + MLP blocks operating over concatenated visual and text tokens with timestep modulation.',
          meta: [
            { k: 'Hidden / Heads', v: '3072 / 24 heads' },
            { k: 'Blocks', v: '38 uniform layers' },
            { k: 'Params', v: '~5.6B' }
          ]
        },
        {
          id: 'vae',
          title: 'AutoencoderKL (VAE Decoder)',
          sub: 'vae/diffusion_pytorch_model.safetensors',
          tag: 'VAE',
          tagClass: 'node-tag-ssm',
          desc: '16-channel latent decoder converting denoised patches into RGB pixels.',
          meta: [
            { k: 'Latent Channels', v: '16' },
            { k: 'Params', v: '83.8M' },
            { k: 'Dtype', v: 'BF16' }
          ]
        }
      ]
    },

    deepseek: {
      name: 'DeepSeek MoE (MLA + Shared/Routed Experts)',
      rule: 'transformer_moe.json',
      format: 'SafeTensors (HF Range) · 1.4 MB headers',
      params: '671B Total / 37B Active per Token',
      layers: '61 MLA Layers (3 Dense + 58 MoE w/ 256 Experts)',
      weightBytes: 671.0 * 1e9,
      isDiffusion: false,
      attnLayers: 61,
      kvHeads: 0,
      headDim: 0,
      mlaLatentDim: 512 + 64,
      recurrentStatePerBatch: 0,
      formulaKey: 'deepseek',
      note: 'MLA caches a single compressed latent + RoPE key instead of full K/V heads.',
      nodes: [
        {
          id: 'mla',
          title: 'Multi-Head Latent Attention (× 61)',
          sub: 'kv_a_proj_with_mqa (512) + qk_rope (64)',
          tag: 'MLA ×61',
          tagClass: 'node-tag-attn',
          desc: 'Compresses keys and values into a single 576-dim latent cache per layer, cutting KV memory by >90% compared to standard MHA.',
          meta: [
            { k: 'KV Latent Dim', v: '512 + 64 RoPE' },
            { k: 'Attention Heads', v: '128' },
            { k: 'Compression', v: 'Single compressed cache' }
          ]
        },
        {
          id: 'moe_router',
          title: 'Aux-Loss-Free MoE Router + Experts (× 58)',
          sub: '256 Routed (Top-8) + 1 Always-On Shared Expert',
          tag: 'MoE ×58',
          tagClass: 'node-tag-moe',
          desc: 'Detects e_score_correction_bias and shared_experts to compute exact active parameters per token (37B) versus total stored weights (671B).',
          meta: [
            { k: 'Experts', v: '256 routed (k=8) + 1 shared' },
            { k: 'Active / Total', v: '37B / 671B (5.5%)' },
            { k: 'Dtype', v: 'FP8' }
          ]
        },
        {
          id: 'mtp',
          title: 'Multi-Token Prediction (MTP) Head',
          sub: 'Speculative lookahead projection layer',
          tag: 'MTP',
          tagClass: '',
          desc: 'Optional speculative decoding module attached after the main 61-layer backbone.',
          meta: [
            { k: 'Depth', v: '1 MTP module' },
            { k: 'Shared Embed', v: 'Tied with backbone' },
            { k: 'Dtype', v: 'BF16' }
          ]
        }
      ]
    },

    mamba2: {
      name: 'Mamba-Codestral-7B (Pure Mamba-2 SSM)',
      rule: 'mamba2_pure.json',
      format: 'SafeTensors (HF Range) · 118 KB header',
      params: '7.28B Total / 7.28B Active',
      layers: '64 Pure Mamba-2 SSM Layers (0 Attention)',
      weightBytes: 14.56 * 1e9,
      isDiffusion: false,
      attnLayers: 0,
      kvHeads: 0,
      headDim: 0,
      mlaLatentDim: 0,
      recurrentStatePerBatch: 64 * (8192 * 128 + 8192 * 3) * 4,
      formulaKey: 'mamba2',
      note: 'Pure SSM: 0 B KV-cache even at 1M tokens; only fixed SSM + Conv1D state is allocated.',
      nodes: [
        {
          id: 'm2_embed',
          title: 'Token Embeddings',
          sub: 'backbone.embeddings.weight · BF16',
          tag: 'Embed',
          tagClass: '',
          desc: '32,768-token vocabulary embedding table with hidden size 4096.',
          meta: [
            { k: 'Shape', v: '[32768, 4096]' },
            { k: 'Dtype', v: 'BF16' },
            { k: 'Config Note', v: 'Sanitizes Infinity in config.json' }
          ]
        },
        {
          id: 'm2_block',
          title: 'Mamba-2 SSM Mixer Block (× 64)',
          sub: 'in_proj split: z | [x, B, C] | dt -> Conv1D -> SSD',
          tag: 'Mamba-2 ×64',
          tagClass: 'node-tag-ssm',
          desc: 'Structured State-Space Duality (SSD) mixer with 128 heads, d_state=128, d_conv=4, and RMSNorm gating.',
          meta: [
            { k: 'd_inner / d_state', v: '8192 / 128' },
            { k: 'KV-Cache', v: '0 B at 1M ctx' },
            { k: 'Fixed State', v: '4.30 MB / layer' }
          ]
        },
        {
          id: 'm2_head',
          title: 'Final RMSNorm + LM Head',
          sub: 'backbone.norm_f + lm_head.weight',
          tag: 'Output',
          tagClass: '',
          desc: 'Projects 4096-dim SSM outputs back to logits.',
          meta: [
            { k: 'Shape', v: '[32768, 4096]' },
            { k: 'Dtype', v: 'BF16' },
            { k: 'Params', v: '134.2M' }
          ]
        }
      ]
    },

    llama3: {
      name: 'Llama-3-8B (GGUF Q4_K_M)',
      rule: 'transformer_dense_gqa_mla.json',
      format: 'Local GGUF v3 (mmap) · 62 KB header',
      params: '8.03B Total / 8.03B Active',
      layers: '32 Uniform GQA Transformer Layers',
      weightBytes: 4.92 * 1e9,
      isDiffusion: false,
      attnLayers: 32,
      kvHeads: 8,
      headDim: 128,
      mlaLatentDim: 0,
      recurrentStatePerBatch: 0,
      formulaKey: 'llama3',
      note: 'Local GGUF v3 Q4_K_M header-only mmap (62 KiB read). GQA cuts KV-cache by 4× vs. MHA.',
      nodes: [
        {
          id: 'l3_embed',
          title: 'Token Embeddings (token_embd.weight)',
          sub: 'GGUF Q4_K · 128,256 vocab',
          tag: 'Embed',
          tagClass: '',
          desc: 'Zero-copy parsed from GGUF v3 tensor index without paging embedding weights.',
          meta: [
            { k: 'Shape', v: '[128256, 4096]' },
            { k: 'ggml_type', v: 'Q4_K (type 12)' },
            { k: 'Params', v: '525.3M' }
          ]
        },
        {
          id: 'l3_block',
          title: 'GQA Transformer Layer (× 32)',
          sub: 'RMSNorm -> GQA (32Q / 8KV) -> SwiGLU FFN',
          tag: 'GQA ×32',
          tagClass: 'node-tag-attn',
          desc: '32 repeated decoder layers with RoPE positional embeddings and residual skip connections.',
          meta: [
            { k: 'Q / KV Heads', v: '32 / 8 (4:1 GQA)' },
            { k: 'FFN Dim', v: '14,336 (SwiGLU)' },
            { k: 'Quant', v: 'Q4_K_M / Q6_K mix' }
          ]
        },
        {
          id: 'l3_head',
          title: 'Output Norm + Output Projection',
          sub: 'output_norm.weight + output.weight · Q6_K',
          tag: 'Output',
          tagClass: '',
          desc: 'Higher-precision Q6_K output head preserving token probability fidelity.',
          meta: [
            { k: 'Shape', v: '[128256, 4096]' },
            { k: 'ggml_type', v: 'Q6_K (type 14)' },
            { k: 'Params', v: '525.3M' }
          ]
        }
      ]
    }
  };

  var state = {
    presetKey: 'qwen35',
    selectedNodeIdx: 1,
    ctxPow: 15,
    batch: 1,
    kvDtype: 'F16',
    theme: 'light'
  };

  function formatBytes(bytes) {
    if (bytes <= 0) return '0 B';
    var units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
    var idx = 0;
    var val = bytes;
    while (val >= 1024 && idx < units.length - 1) {
      val /= 1024;
      idx += 1;
    }
    var decimals = idx >= 3 ? 2 : idx >= 2 ? 1 : 0;
    return val.toFixed(decimals) + ' ' + units[idx];
  }

  function formatCtxLabel(ctx) {
    var shortLabel = ctx >= 1048576 ? '1M' : Math.round(ctx / 1024) + 'K';
    return ctx.toLocaleString('en-US') + ' (' + shortLabel + ')';
  }

  var MATH_NS = 'http://www.w3.org/1998/Math/MathML';

  function mEl(tag, children, attrs) {
    var el = document.createElementNS(MATH_NS, tag);
    if (attrs) {
      for (var k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {
          el.setAttribute(k, attrs[k]);
        }
      }
    }
    if (typeof children === 'string') {
      el.textContent = children;
    } else if (Array.isArray(children)) {
      for (var i = 0; i < children.length; i++) {
        el.appendChild(children[i]);
      }
    }
    return el;
  }

  function mSub(base, sub) {
    return mEl('msub', [base, sub]);
  }

  function mSubSup(base, sub, sup) {
    return mEl('msubsup', [base, sub, sup]);
  }

  function mId(s) { return mEl('mi', s); }
  function mTxt(s) { return mEl('mtext', s); }
  function mNum(s) { return mEl('mn', s); }
  function mOp(s) { return mEl('mo', s); }
  function mRow(arr) { return mEl('mrow', arr); }
  function mSpace() { return mEl('mspace', null, { width: '1.2em' }); }

  function renderFormula(formulaKey) {
    var box = document.getElementById('calc-formula');
    if (!box) return;
    box.textContent = '';

    var math = mEl('math', [], { display: 'block' });
    if (formulaKey === 'deepseek') {
      math.appendChild(mRow([
        mSubSup(mTxt('VRAM'), mTxt('KV'), mTxt('MLA')),
        mOp('='),
        mSub(mId('L'), mTxt('attn')),
        mOp('⋅'),
        mOp('('),
        mSub(mId('r'), mTxt('kv')),
        mOp('+'),
        mSub(mId('d'), mTxt('rope')),
        mOp(')'),
        mOp('⋅'),
        mId('T'),
        mOp('⋅'),
        mId('B'),
        mOp('⋅'),
        mSub(mId('b'), mTxt('kv')),
        mOp(','),
        mSpace(),
        mSub(mId('r'), mTxt('kv')),
        mOp('='),
        mNum('512'),
        mOp(','),
        mSpace(),
        mSub(mId('d'), mTxt('rope')),
        mOp('='),
        mNum('64')
      ]));
    } else if (formulaKey === 'qwen35') {
      math.appendChild(mRow([
        mSub(mTxt('VRAM'), mTxt('KV')),
        mOp('='),
        mNum('2'),
        mOp('⋅'),
        mSub(mId('L'), mTxt('attn')),
        mOp('⋅'),
        mSub(mId('n'), mTxt('kv')),
        mOp('⋅'),
        mSub(mId('d'), mId('h')),
        mOp('⋅'),
        mId('T'),
        mOp('⋅'),
        mId('B'),
        mOp('⋅'),
        mSub(mId('b'), mTxt('kv')),
        mOp(','),
        mSpace(),
        mSub(mTxt('VRAM'), mTxt('Δ')),
        mOp('='),
        mSub(mId('L'), mTxt('Δ')),
        mOp('⋅'),
        mId('B'),
        mOp('⋅'),
        mOp('('),
        mSub(mId('n'), mId('v')),
        mSub(mId('d'), mId('k')),
        mSub(mId('d'), mId('v')),
        mOp('+'),
        mNum('3'),
        mSub(mId('d'), mTxt('in')),
        mOp(')'),
        mOp('⋅'),
        mNum('4')
      ]));
    } else if (formulaKey === 'flux1') {
      math.appendChild(mRow([
        mSub(mTxt('VRAM'), mTxt('KV')),
        mOp('='),
        mNum('0'),
        mSpace(),
        mSub(mTxt('VRAM'), mTxt('total')),
        mOp('='),
        mSub(mTxt('VRAM'), mTxt('weights'))
      ]));
    } else if (formulaKey === 'mamba2') {
      math.appendChild(mRow([
        mSub(mTxt('VRAM'), mTxt('KV')),
        mOp('='),
        mNum('0'),
        mOp(','),
        mSpace(),
        mSub(mTxt('VRAM'), mTxt('state')),
        mOp('='),
        mSub(mId('L'), mTxt('ssm')),
        mOp('⋅'),
        mId('B'),
        mOp('⋅'),
        mOp('('),
        mSub(mId('d'), mTxt('in')),
        mId('N'),
        mOp('+'),
        mSub(mId('d'), mTxt('in')),
        mOp('('),
        mSub(mId('k'), mId('c')),
        mOp('−'),
        mNum('1'),
        mOp(')'),
        mOp(')'),
        mOp('⋅'),
        mNum('4')
      ]));
    } else {
      math.appendChild(mRow([
        mSubSup(mTxt('VRAM'), mTxt('KV'), mTxt('GQA')),
        mOp('='),
        mNum('2'),
        mOp('⋅'),
        mSub(mId('L'), mTxt('attn')),
        mOp('⋅'),
        mSub(mId('n'), mTxt('kv')),
        mOp('⋅'),
        mSub(mId('d'), mId('h')),
        mOp('⋅'),
        mId('T'),
        mOp('⋅'),
        mId('B'),
        mOp('⋅'),
        mSub(mId('b'), mTxt('kv')),
        mOp(','),
        mSpace(),
        mEl('mfrac', [mSub(mId('n'), mId('q')), mSub(mId('n'), mTxt('kv'))]),
        mOp('='),
        mEl('mfrac', [mNum('32'), mNum('8')]),
        mOp('='),
        mNum('4'),
        mOp('×')
      ]));
    }

    box.appendChild(math);
  }

  function setText(id, value) {
    var el = document.getElementById(id);
    if (el) el.textContent = value;
  }

  function renderInspector(node) {
    setText('inspector-name', node.title);
    setText('inspector-badge', node.tag);
    setText('inspector-desc', node.desc);

    var metaBox = document.getElementById('inspector-meta');
    if (!metaBox) return;
    metaBox.textContent = '';

    for (var i = 0; i < node.meta.length; i++) {
      var item = node.meta[i];
      var card = document.createElement('div');
      card.className = 'meta-kv';

      var label = document.createElement('span');
      label.textContent = item.k;

      var val = document.createElement('code');
      val.textContent = item.v;

      card.appendChild(label);
      card.appendChild(val);
      metaBox.appendChild(card);
    }
  }

  function renderGraph(preset) {
    var canvas = document.getElementById('graph-canvas');
    if (!canvas) return;
    canvas.textContent = '';

    if (state.selectedNodeIdx >= preset.nodes.length) {
      state.selectedNodeIdx = 0;
    }

    for (var i = 0; i < preset.nodes.length; i++) {
      (function (idx, node) {
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'graph-node' + (idx === state.selectedNodeIdx ? ' is-selected' : '');

        var left = document.createElement('span');
        var title = document.createElement('span');
        title.className = 'node-title';
        title.textContent = node.title;

        var sub = document.createElement('span');
        sub.className = 'node-sub';
        sub.textContent = node.sub;

        left.appendChild(title);
        left.appendChild(sub);

        var tag = document.createElement('span');
        tag.className = 'node-tag' + (node.tagClass ? ' ' + node.tagClass : '');
        tag.textContent = node.tag;

        btn.appendChild(left);
        btn.appendChild(tag);

        btn.addEventListener('click', function () {
          state.selectedNodeIdx = idx;
          renderGraph(preset);
        });

        canvas.appendChild(btn);

        if (idx < preset.nodes.length - 1) {
          var arrow = document.createElement('div');
          arrow.className = 'graph-arrow';
          arrow.setAttribute('aria-hidden', 'true');
          arrow.textContent = '↓';
          canvas.appendChild(arrow);
        }
      })(i, preset.nodes[i]);
    }

    renderInspector(preset.nodes[state.selectedNodeIdx]);
  }

  function computeAndRenderMemory(preset) {
    var ctx = Math.pow(2, state.ctxPow);
    var batch = state.batch;
    var kvBpe = KV_BYTES_PER_ELEM[state.kvDtype] || 2.0;

    setText('ctx-value', formatCtxLabel(ctx));

    var weightBytes = preset.weightBytes;
    var kvBytes = 0;
    if (!preset.isDiffusion && preset.attnLayers > 0) {
      if (preset.mlaLatentDim > 0) {
        kvBytes = preset.attnLayers * preset.mlaLatentDim * ctx * batch * kvBpe;
      } else {
        kvBytes = 2 * preset.attnLayers * preset.kvHeads * preset.headDim * ctx * batch * kvBpe;
      }
    }
    var stateBytes = preset.recurrentStatePerBatch * batch;
    var totalBytes = weightBytes + kvBytes + stateBytes;

    setText('vram-total', formatBytes(totalBytes));
    setText('vram-weights', formatBytes(weightBytes));
    setText('vram-kv', formatBytes(kvBytes));
    setText('vram-state', formatBytes(stateBytes));
    renderFormula(preset.formulaKey);
    setText('calc-note', preset.note);

    // Update CSP-safe SVG stacked bar via attributes (no inline style strings)
    var totalWidth = 400;
    var wWeights = totalBytes > 0 ? (weightBytes / totalBytes) * totalWidth : 0;
    var wKv = totalBytes > 0 ? (kvBytes / totalBytes) * totalWidth : 0;
    var wState = totalBytes > 0 ? (stateBytes / totalBytes) * totalWidth : 0;

    var barWeights = document.getElementById('bar-weights');
    var barKv = document.getElementById('bar-kv');
    var barState = document.getElementById('bar-state');

    if (barWeights && barKv && barState) {
      barWeights.setAttribute('x', '0');
      barWeights.setAttribute('width', wWeights.toFixed(2));

      barKv.setAttribute('x', wWeights.toFixed(2));
      barKv.setAttribute('width', wKv.toFixed(2));

      barState.setAttribute('x', (wWeights + wKv).toFixed(2));
      barState.setAttribute('width', wState.toFixed(2));
    }
  }

  function renderPreset() {
    var preset = PRESETS[state.presetKey];
    if (!preset) return;

    setText('summary-rule', preset.rule);
    setText('summary-format', preset.format);
    setText('summary-params', preset.params);
    setText('summary-layers', preset.layers);

    renderGraph(preset);
    computeAndRenderMemory(preset);
  }

  function init() {
    // Preset buttons
    var tabs = document.getElementById('preset-tabs');
    if (tabs) {
      var buttons = tabs.querySelectorAll('.preset-btn');
      for (var i = 0; i < buttons.length; i++) {
        buttons[i].addEventListener('click', function (ev) {
          var target = ev.currentTarget;
          var key = target.getAttribute('data-preset');
          if (!key || !PRESETS[key]) return;

          state.presetKey = key;
          state.selectedNodeIdx = 1;

          for (var j = 0; j < buttons.length; j++) {
            var active = buttons[j] === target;
            buttons[j].classList.toggle('is-active', active);
            buttons[j].setAttribute('aria-selected', active ? 'true' : 'false');
          }
          renderPreset();
        });
      }
    }

    // Memory controls
    var ctxSlider = document.getElementById('ctx-slider');
    if (ctxSlider) {
      ctxSlider.addEventListener('input', function () {
        state.ctxPow = parseInt(ctxSlider.value, 10) || 15;
        computeAndRenderMemory(PRESETS[state.presetKey]);
      });
    }

    var batchSelect = document.getElementById('batch-select');
    if (batchSelect) {
      batchSelect.addEventListener('change', function () {
        state.batch = parseInt(batchSelect.value, 10) || 1;
        computeAndRenderMemory(PRESETS[state.presetKey]);
      });
    }

    var kvSelect = document.getElementById('kv-dtype-select');
    if (kvSelect) {
      kvSelect.addEventListener('change', function () {
        state.kvDtype = kvSelect.value || 'F16';
        computeAndRenderMemory(PRESETS[state.presetKey]);
      });
    }

    // Theme toggle (Light default, in-memory only — zero cookies / zero localStorage)
    var themeBtn = document.getElementById('theme-toggle');
    if (themeBtn) {
      themeBtn.addEventListener('click', function () {
        state.theme = state.theme === 'light' ? 'dark' : 'light';
        document.documentElement.setAttribute('data-theme', state.theme);
        var nextLabel = state.theme === 'light' ? 'Dark Theme' : 'Light Theme';
        themeBtn.textContent = nextLabel;
        themeBtn.setAttribute('aria-label', 'Switch to ' + nextLabel.toLowerCase());
      });
    }

    renderPreset();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
