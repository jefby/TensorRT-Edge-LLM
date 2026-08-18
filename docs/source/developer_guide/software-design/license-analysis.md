# TensorRT Edge-LLM 闭源/专有代码分析

> **分析日期**: 2026-07-30（基于 v0.10.0 / main 分支）
> **仓库**: TensorRT-Edge-LLM（NVIDIA）

---

## 1. 结论概览

仓库内 **1143 个源码文件（cpp/h/cu/cuh/hpp/py）中约 99% 为 Apache-2.0 开源**，但存在 **2 处 NVIDIA 专有许可的源码组件**，均位于 `kernelSrcs/`（内核生成源码目录）。此外，**构建和运行依赖若干闭源二进制库**（TensorRT SDK、CUDA、NCCL 等），见 §3。

---

## 2. 仓库内闭源源码（有源码但许可非开源）

### 2.1 `kernelSrcs/xqa/` — NVIDIA TensorRT 专有许可（核心风险点）

| 项 | 内容 |
|---|---|
| **许可** | `NVIDIA TensorRT Source Code License Agreement` |
| **源码文件** | 15 个：`mha.cu`、`mha.h`、`mhaUtils.cuh`、`mha_components.cuh`、`mha_stdheaders.cuh`、`mma.cuh`、`utils.cuh`、`utils.h`、`defines.h`、`barriers.cuh`、`ldgsts.cuh`、`cuda_hint.cuh`、`platform.h`、`specDec.h`、`gen_cubins.py`（+ `README.md`、`adapt_source.patch`） |
| **来源** | 从 TensorRT-LLM commit `a4b4ed45` 移植的 **XQA 解码注意力内核**（generation 阶段 MQA/GQA 优化） |
| **构建集成** | `cmake/XQACubins.cmake` 在构建时调用 `gen_cubins.py` 生成 cubin，链接进 `edgellmKernels` / `edgellmCore` |
| **运行时调用方** | `cpp/kernels/decodeAttentionKernels/decoderXQARunner.cpp`、`cpp/plugins/attentionPlugin/attentionPlugin.cpp`（decode FMHA 路径） |
| **风险** | 所有依赖 XQA 的 decode 推理路径间接包含闭源代码；若需完全开源必须替换或单独分发 |

### 2.2 `kernelSrcs/fmha_cutedsl_blackwell/fmha_helpers.py` — NVIDIA EULA 专有

| 项 | 内容 |
|---|---|
| **许可** | `LicenseRef-NvidiaProprietary`（引用 [CUTLASS Python DSL EULA](https://docs.nvidia.com/cutlass/media/docs/pythonDSL/license.html)） |
| **用途** | Blackwell（SM100/101/110）FMHA CUTEDSL 内核辅助函数 |
| **注意** | 同目录 `fmha.py`、`calibrate_skip_softmax.py` 为 Apache-2.0；仅此 1 个文件专有 |

### 2.3 开源但非 Apache-2.0（BSD-3-Clause，3 个文件）

来自 CUTEDSL/CUTLASS 项目派生，可自由使用但须保留版权声明：

- `kernelSrcs/f16_moe_cutedsl/grouped_gemm_blackwell.py`
- `kernelSrcs/nvfp4_moe_cutedsl/blockscaled_contiguous_gather_grouped_gemm_act_fusion.py`
- `kernelSrcs/nvfp4_moe_cutedsl/blockscaled_contiguous_grouped_gemm_finalize_fusion.py`

---

## 3. 闭源二进制库（无源码，构建/运行依赖）

这些是**外部闭源依赖**，不在本仓库内，由 NVIDIA 或第三方提供：

| 库 | 许可 | 用途 | 获取方式 |
|---|---|---|---|
| **TensorRT** | NVIDIA TensorRT 许可（闭源，免费分发的二进制 SDK） | ONNX→TRT 引擎编译、运行时推理 | `pip install tensorrt` 或官网下载，需 `TRT_PACKAGE_DIR` |
| **CUDA Toolkit** | NVIDIA EULA（闭源，含 EULA 许可头文件） | GPU 驱动运行时、CUDA 运行时、cuBLAS/cuFFT/cuSPARSE | NVIDIA 官网 / NGC 容器 |
| **cuDNN** | NVIDIA EULA（闭源） | 深度神经网络原语（可能用于注意力等） | NVIDIA 官网 |
| **NCCL** | NVIDIA EULA（闭源） | v0.10.0 多设备张量并行集合通信 | NGC 容器 / pip |
| **CUTLASS DSL 预编译内核产物** | 受 `fmha_helpers.py` EULA 约束 | Blackwell FMHA / MoE / GEMM AOT 内核（`.o`/`.h`，构建时由 `build_cutedsl.py` 生成，不入库） | 本地生成，需合法 CUDA/CUTLASS 环境 |
| **libNvInfer_edgellm_plugin** | 本仓库 Apache-2.0（但链接上述闭源库） | TRT 插件（编译产物） | 本仓库构建 |

> 注：`llm_build` / `llm_inference` 生成的 `.engine` 文件也是闭源二进制产物（TRT 引擎格式），不可跨版本移植。

---

## 4. 确认开源的部分

- `cpp/`（builder/runtime/kernels/plugins/tokenizer/multimodal/sampler）— 全部 Apache-2.0
- `tensorrt_edgellm/`、`experimental/`、`examples/`、`tests/`、`unittests/` — 全部 Apache-2.0
- 仓库内**无预编译二进制入库**（cubin/so/a/engine 均在构建时生成）
- 第三方子模块全部开源：NVTX（Apache-2.0+LLVM）、googletest（BSD-3）、nlohmannJson（MIT）、miniaudio（Public Domain/MIT-0）、stb（Public Domain/MIT）

---

## 5. 合规风险提示

1. `kernelSrcs/xqa/` 是最大闭源风险点：标注为 TensorRT 专有许可，却被 decode 注意力路径核心引用。完全开源需替换为自研/CUTEDSL 内核或单独分发。
2. CUTLASS DSL 生成的 AOT 内核产物继承 `fmha_helpers.py` 的 EULA 限制，分发时需注意。
3. 构建产物（`.engine`、`.so`）链接闭源 TensorRT/CUDA/NCCL，再分发需遵守各自 EULA。
4. BSD-3-Clause 文件再分发需保留版权声明。

---

## 6. HuggingFace 权重 / GGUF 使用指南

### 6.1 支持的权重格式（**重要**）

本项目**只接受 HuggingFace 原生格式**，**不支持 GGUF**（全仓库无 GGUF 代码）：

| 格式 | 支持 | 说明 |
|---|---|---|
| `model.safetensors`（单文件） | ✅ 首选 | 推荐格式 |
| `model.safetensors.index.json`（多分片） | ✅ | 大模型分片加载 |
| `pytorch_model.bin` / `.index.json` | ✅ 回退 | PyTorch pickle，兼容旧模型 |
| `*.gguf` | ❌ **不支持** | llama.cpp 生态格式，无法直接使用 |
| `config.json` + tokenizer 文件 | ✅ 必需 | 架构元数据 + 分词器 |

### 6.2 使用 HuggingFace 下载权重（正确姿势）

> ⚠️ 注意：`AutoModel.from_pretrained` 的**权重加载是本地文件操作**（`load_weights` 只读本地 safetensors）。虽然 `checkpoint_utils.py` 对非本地路径会尝试 `hf_hub_download(model_dir, "config.json")`，但这**仅用于配置回退**，不会下载权重文件。因此必须**先手动下载到本地目录**再走导出流程。

```bash
# 方式 A：huggingface-cli（推荐）
pip install huggingface_hub
hf auth login          # 先登录（gated 模型必须，如 Llama/Phi-4-multimodal）
hf download Qwen/Qwen3-0.6B --local-dir ./models/Qwen3-0.6B

# 方式 B：Python API（批量/脚本化）
python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('Qwen/Qwen3-0.6B', local_dir='./models/Qwen3-0.6B')"

# 下载完成后，本地目录包含：
#   config.json, model.safetensors, tokenizer.json, tokenizer_config.json ...
```

然后正常走三阶段流水线（本地路径）：

```bash
tensorrt-edgellm-export ./models/Qwen3-0.6B ./onnx_out        # 1. 导出
llm_build --onnxDir=./onnx_out --engineDir=./engines \       # 2. 构建
          --maxBatchSize=1 --maxInputLen=1024 --maxKVCacheCapacity=4096
llm_inference --engineDir=./engines ...                       # 3. 推理
```

gated 模型（Llama 3.x / Phi-4-Multimodal / Alpamayo-R1 等）需先在 HuggingFace 网页接受条款，再用 `hf auth login` 登录（read 权限 token 即可）。

### 6.3 GGUF 怎么办？

项目**不支持 GGUF**，因为：

- GGUF 是 llama.cpp 生态的量化权重格式（`q4_K_M` 等），本项目编译器只接受 HF safetensors + `config.json` 元数据；
- `tensorrt_edgellm` 需要 `config.json` 中的架构字段（`model_type`、`num_hidden_layers`、RoPE 参数、量化配置等）来构建模型，GGUF 没有等效元数据契约；
- 若手头只有 GGUF 文件，可行路径（按推荐顺序）：
  1. **直接从 HF 下载原生 safetensors 权重**（推荐，同 6.2）—— 绝大多数公开模型都能找到；
  2. 用 llama.cpp 的 `convert_hf_to_gguf.py` **反向**操作不现实（该工具只支持 HF→GGUF），需用第三方工具（如 `gguf-to-torch` / `convert_gguf`）把 GGUF 转回 HF 格式再清洗 config —— **不推荐**，转换有精度损失且需手工补 config.json；
  3. 自行量化：下载 FP16/BF16 safetensors 后用本项目自带 `tensorrt-edgellm-quantize` 做 FP8/NVFP4/INT4-AWQ 量化（比 GGUF 更贴近 TRT 优化路径）。
