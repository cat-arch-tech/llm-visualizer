# ModelViz — Local-First ML Model Visualizer

**ModelViz** (`modelviz-gui.exe`, `modelviz-cli.exe`, `libmodelviz`) is an ultra-lightweight, local-first C++20/C17 application for inspecting and visualizing machine learning model architectures, parameter distributions, quantization formats, and runtime memory/state footprints—**without loading or downloading tensor weight payloads**.

- **Standalone Native Windows GPU App (`modelviz-gui.exe`):** Pure C++20 + **Dear ImGui + Win32 + DirectX 11**, statically linked against `modelviz_core.lib` (~1 MB single executable, ~15–25 MB RAM, 60fps GPU-rendered, zero browser/WebView2/Node/Python/Rust runtime).
- **Zero Weight Loading:** Inspects local `.gguf` and `.safetensors` files via zero-copy header-only memory mapping (`MapViewOfFile` on Windows, portable `FILE*` fallback).
- **Kilobyte Remote Inspection:** Inspects multi-gigabyte Hugging Face `.safetensors` repositories over HTTPS using HTTP `Range: bytes=0-7` and `Range: bytes=8-{8+N-1}` requests—downloading only metadata headers, never weights.
- **Strictly Local-First & Private:** Zero telemetry, zero accounts, and zero network requests unless you explicitly click **Inspect HF (Range)** or pass `--hf` / `https://` / `hf://` on the CLI.
- **Portable Core, Platform-Tailored Frontends:** All parsers, declarative architecture rules, memory estimators, and ImGui UI rendering (`gui/ui_app.cpp`) are 100% OS-agnostic C++20—allowing macOS (Cocoa + Metal), Linux (SDL2/GLFW + OpenGL/Vulkan), and Android (NDK/JNI + `mv_open_fd`) to reuse the exact same core and UI code while tailoring only the thin OS host.

---

## Table of Contents
- [For End Users](#for-end-users)
  - [Native Windows Desktop App (`modelviz-gui.exe`)](#native-windows-desktop-app-modelviz-guiexe)
  - [Supported Formats & Architectures](#supported-formats--architectures)
  - [CLI Quick Start & Reference](#cli-quick-start--reference)
- [For Developers](#for-developers)
  - [Architecture & Platform-Tailored Strategy](#architecture--platform-tailored-strategy)
  - [Directory Layout](#directory-layout)
  - [Building on Windows 11 (MSVC)](#building-on-windows-11-msvc)
  - [Running Tests (CTest)](#running-tests-ctest)
  - [Using the Portable C ABI (`modelviz.h`)](#using-the-portable-c-abi-modelvizh)
  - [Adding New Architectures Without Recompiling](#adding-new-architectures-without-recompiling)
- [License & Third-Party Notices](#license--third-party-notices)

---

## For End Users

### Native Windows Desktop App (`modelviz-gui.exe`)

Launch directly after building:
```powershell
.\build\windows-x64\Release\modelviz-gui.exe
```
You can also **drag and drop** any `.gguf`, `.safetensors`, `model.safetensors.index.json`, or model directory directly onto the window (or pass a path on the command line).

**Included Interactive Views:**
1. **Collapsible Architecture Graph + Inspector Drawer:** Groups repeated layers (`× N`) and hybrid macro-cycles, expands any block to show internal branches, gate splits (`z | [x, B, C] | dt`), MoE routers + shared experts, and dashed residual skip connections. Click any node to inspect tensors, shapes, dtypes, and active vs. total parameters.
2. **Interactive Memory & State Calculator:** Logarithmic **`1K` to `1M` token** context slider, batch size, and KV-cache / state dtype selectors—computing exact static weight bytes, dynamic **KV-cache VRAM** (counting *only* attention layers, with GQA/sliding-window/MLA compression), and **constant-size recurrent state** (`SSM + Conv1D + DeltaNet`).
3. **GPU Parameter Treemap:** Proportional drill-down treemap with hover tooltips and breadcrumbs.
4. **Virtualized Tensor Table & Raw Metadata Explorer:** Instant search and dtype filtering across 50,000+ tensors (`ImGuiListClipper`), plus side-by-side raw GGUF KV metadata and sanitized `config.json` viewer.

### Supported Formats & Architectures
- **Formats:**
  - Local **`.gguf` (v2 & v3)** — all standard float/int types and GGUF K-quants / I-quants / TQ / MXFP4 (`ggml_type` 0..39).
  - Local **`.safetensors`** — single files, sharded `model.safetensors.index.json` directories, and sibling `config.json` (with lenient sanitization of `Infinity`/`-Infinity`/`NaN` tokens from `Mamba2Config`).
  - Remote **Hugging Face `.safetensors` repos** — fetched in kilobytes via HTTP `Range` requests (`HF_TOKEN` supported for gated repos).
- **Declarative Architecture Rules (`rules/*.json`):**
  - Dense, GQA, and MLA Transformers (Llama, Qwen, Mistral, Gemma, DeepSeek-MLA)
  - Mixture-of-Experts (MoE) with aux-loss-free `e_score_correction_bias` and always-on `shared_experts` (reporting total vs. active parameters per token)
  - Pure Mamba-2 SSM (`Mamba-Codestral-7B`) and Gated DeltaNet
  - Hybrid Interleaved Architectures (`NemotronH` `hybrid_override_pattern` + MTP heads; `Qwen3.5` `3 × Gated DeltaNet → 1 × Gated Attention` repeating macro-cycles)
  - Diffusion & Diffusers Pipelines (**MMDiT / DiT**: Flux.1, SD3/3.5, Wan2.1, CogVideoX with Double-Stream + Single-Stream blocks; **UNet**: SDXL, SD 1.5 with Down/Mid/Up + U-Net skip connections; full local & remote Hugging Face `model_index.json` multi-component pipelines including `transformer`, `unet`, `vae`, and `text_encoder*` subgraphs)
  - Multimodal VLMs (separate Vision/Audio encoder subgraphs + Projector + Language backbone)
  - Graceful Fallback (hierarchical prefix-clustered module tree + parameter treemap for unknown architectures)

### CLI Quick Start & Reference

```powershell
# Inspect a local GGUF file (zero-copy header mapping)
.\build\windows-x64\Release\modelviz-cli.exe C:\models\llama-3-8b-q4_k_m.gguf --ctx 32768

# Inspect a local SafeTensors directory and export reconstructed architecture graph JSON
.\build\windows-x64\Release\modelviz-cli.exe C:\models\Mamba-Codestral-7B-v0.1 --graph --rules-dir rules

# Inspect a public or gated Hugging Face repo via HTTP Range (never downloads weights)
.\build\windows-x64\Release\modelviz-cli.exe --hf mistralai/Mamba-Codestral-7B-v0.1 --ctx 131072
```

| Flag | Description |
| :--- | :--- |
| `--hf` | Treat the target as a Hugging Face repository (`owner/repo[@rev]`). |
| `--json` / `--compact-json` | Emit RFC 8259 model inspection report JSON. |
| `--graph` | Emit reconstructed collapsible architecture graph & treemap JSON. |
| `--rules-dir <dir>` | Path to external declarative JSON architecture rules (default: `./rules`). |
| `--ctx <tokens>` | Estimate static + KV-cache + recurrent state VRAM at context length. |
| `--kv-dtype <dtype>` | KV-cache dtype: `F16`, `BF16`, `FP8`, `Q8_0`, `Q4_0`, `F32` (default: `F16`). |
| `--batch <B>` | Batch size for VRAM estimation (default: `1`). |
| `--stdio` | Force portable `FILE*` I/O instead of OS memory mapping. |
| `--hf-token <token>` | Explicit Hugging Face Bearer token (overrides `HF_TOKEN`). |

---

## For Developers

### Architecture & Platform-Tailored Strategy
ModelViz separates its **100% portable C++20/C17 core** from thin, OS-tailored platform layers:

1. **Portable Core (`core/common/`, `core/json/`, `core/model/`, `core/formats/`, `core/hf/`, `core/graph/`, `core/api/`):** Zero `#ifdef _WIN32`, zero `<windows.h>`, compiles with standard C++20 on MSVC, Clang, and GCC.
2. **Narrow Platform I/O Layer (`core/platform/`):**
   - `RandomAccessSource`: `file_source_win32.cpp` (`MapViewOfFile`) + portable `file_source_stdio.cpp` + `file_source_buffer.cpp`. Ready for POSIX `mmap` (Linux/macOS) and Android SAF `fd` adapters.
   - `HttpRangeClient`: `http_winhttp.cpp` (zero-dep Windows 11 TLS 1.2/1.3). Ready for `libcurl` (Linux), `NSURLSession` (macOS), or JNI/`OkHttp` (Android).
3. **Platform-Tailored Native UIs:**
   - **Shared Portable UI (`gui/ui_app.cpp`):** 100% OS-agnostic Dear ImGui rendering and async inspection logic.
   - **Windows 11 Host (`gui/main_win32_dx11.cpp`):** Native Win32 + DirectX 11 (`modelviz-gui.exe`), native `IFileOpenDialog`, and `WM_DROPFILES`.
   - **Future macOS / Linux Hosts:** Reuse `gui/ui_app.cpp` + `modelviz_core` unchanged, swapping only a ~200-line Cocoa+Metal (`main_macos_metal.mm`) or SDL2/GLFW+OpenGL/Vulkan (`main_linux_gl.cpp`) host.
   - **Optional Web/Tauri v2 Shell (`app/`):** Also included for teams preferring React + Tauri v2 bound to `libmodelviz` via `include/modelviz.h`.

### Directory Layout

```text
llm-visualizer/
├── CMakeLists.txt
├── CMakePresets.json              # windows-x64 (MSVC), linux-x64, macos-arm64, android-arm64
├── LICENSE                        # GNU AGPL-3.0
├── THIRD_PARTY_NOTICES.txt        # MIT notices for yyjson & Dear ImGui
├── include/modelviz.h             # Portable C17/C23 public ABI
├── rules/*.json                   # External declarative JSON architecture rules
├── third_party/
│   ├── yyjson/                    # Vendored yyjson 0.10.0 (MIT)
│   └── imgui/                     # Vendored Dear ImGui v1.91.8 (MIT)
├── core/                          # Portable C++20 engine + narrow core/platform/ layer
├── gui/
│   ├── ui_app.hpp / ui_app.cpp    # Portable OS-agnostic Dear ImGui UI
│   └── main_win32_dx11.cpp        # Native Windows 11 Win32 + DirectX 11 host
├── cli/main.cpp                   # Portable modelviz-cli linked against modelviz.h
├── app/                           # Optional Tauri v2 + TypeScript + React frontend
├── docs/                          # GitHub Pages static demo site (SEO/GEO + llms.txt)
└── tests/                         # 8 CTest unit/integration suites + pure C17 ABI test
```

### Building on Windows 11 (MSVC)

**Prerequisites:** Windows 11 (x64), Visual Studio 2022/2026 (Desktop C++ workload), CMake `>= 3.22`.

```powershell
cmake --preset windows-x64
cmake --build --preset windows-x64-release
```

Build outputs in `build/windows-x64/Release/`:
- **`modelviz-gui.exe`** (+ copied `rules/` folder) — standalone native Windows GPU desktop app (zero DLLs required).
- **`modelviz-cli.exe`** + **`modelviz.dll`** — CLI & shared C ABI library.

### Running Tests (CTest)

```powershell
ctest --preset windows-x64-release --output-on-failure --verbose
```

### Using the Portable C ABI (`modelviz.h`)
All desktop, CLI, and mobile bindings call `include/modelviz.h` (`mv_open_path`, `mv_open_buffer`, `mv_open_fd`, `mv_open_hf_repo`, `mv_model_to_json`, `mv_model_reconstruct_graph_json`, `mv_model_estimate_memory`).

### Adding New Architectures Without Recompiling
Drop a new `.json` rule file into `rules/` defining `id`, `name`, `priority`, `match` predicates (`arch_patterns`, `config_any_keys`, `tensor_any_substrings`), `layer_pattern` (`uniform`, `pattern_string`, `repeating_cycle`, or `delegate_backbone`), and `block_templates`. Both `modelviz-gui.exe` and `modelviz-cli.exe` load it dynamically at startup.

---

## License & Third-Party Notices

- **Project License:** Licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [LICENSE](LICENSE).
- **Third-Party Software (MIT License, AGPL-3.0 compatible):** See [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) for `yyjson` v0.10.0 and `Dear ImGui` v1.91.8.
