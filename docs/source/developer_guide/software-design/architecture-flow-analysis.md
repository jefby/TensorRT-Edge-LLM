# TensorRT Edge-LLM 软件架构流程分析

> **版本**: 基于 v0.10.0（main 分支合并后最新代码）
> **生成日期**: 2026-07-30（首次生成）→ 2026-07-30（v0.10.0 更新）

---

## 1. 整体架构概览

TensorRT Edge-LLM 是一个面向边缘设备（Jetson Orin、DRIVE Thor、DRIVE AGX 平台）的 **C++/CUDA/Python 混合推理运行时**，用于部署大语言模型（LLM）和视觉语言模型（VLM）。

### 1.1 三阶段流水线

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Stage 1:        │     │  Stage 2:        │     │  Stage 3:        │
│  Python 导出     │ ──▶ │  C++ 引擎构建    │ ──▶ │  C++ 运行时推理  │
│  (Checkpoint →   │     │  (ONNX → TRT     │     │  (TRT Engine →   │
│   ONNX + 侧车)   │     │   Engine + 配置)  │     │  文本/音频/动作生成) │
└─────────────────┘     └─────────────────┘     └─────────────────┘
       │                        │                        │
       ▼                        ▼                        ▼
  tensorrt_edgellm/          cpp/builder/             cpp/runtime/
  (Python package)           (C++ 构建工具)            (C++ 推理库)
```

---

## 2. Stage 1: Python ONNX 导出前端

### 2.1 架构层次

| 层次 | 模块/文件 | 职责 |
|------|-----------|------|
| **入口** | `tensorrt_edgellm/scripts/export.py` | CLI 协调器：分类模型组件，驱动文本/视觉/音频/TTS/推测解码导出 |
| **模型工厂** | `tensorrt_edgellm/model.py` | `AutoModel.from_pretrained()` 工厂，基于注册表的 `model_type` 分发 |
| **配置解析** | `tensorrt_edgellm/config.py` | `ModelConfig` / `QuantConfig` — 解析 `config.json` 和 `hf_quant_config.json` |
| **检查点加载** | `tensorrt_edgellm/checkpoint/loader.py` | Safetensors 权重加载与量化张量重打包 |
| **ONNX 导出** | `tensorrt_edgellm/onnx/export.py` | 使用 `torch.onnx.export(dynamo=True)` 导出 |
| **自定义操作** | `tensorrt_edgellm/onnx/onnx_custom_schemas.py` | TensorRT Edge-LLM ONNX 自定义操作定义 |
| **Dynamo 翻译** | `tensorrt_edgellm/onnx/dynamo_translations.py` | PyTorch 自定义操作 → ONNX 节点的翻译规则 |
| **量化** | `tensorrt_edgellm/quantization/quantize.py` | 独立检查点量化包 |

### 2.2 数据流

```
检查点目录
  │
  ├─ config.json → ModelConfig (model_type, hidden_size, num_layers, ...)
  ├─ hf_quant_config.json → QuantConfig (fp8, int4_awq, nvfp4, ...)
  ├─ *.safetensors → 权重张量
  └─ tokenizer.* → 分词器文件
        │
        ▼
AutoModel.from_pretrained(model_dir)
        │
        ├─ load_checkpoint_config_dicts()  ── 读取并规范化配置
        ├─ ModelConfig.from_pretrained()    ── 构建完整配置对象
        ├─ 分发模型类型:
        │   ├─ 注册表中的特定模型 → Qwen3_5CausalLM, Qwen3MoeCausalLM, ...
        │   └─ 默认 → CausalLM (models/default/modeling_default.py)
        ├─ load_weights()                   ── 加载并重打包权重
        └─ 导出:
            ├─ export_onnx()                ── 导出 LLM 主干到 ONNX
            ├─ export_encoder.py            ── 导出视觉/音频编码器
            └─ write_runtime_artifacts()    ── 导出侧车文件
```

### 2.3 ONNX 图约定

导出图覆盖 **prefill（past_len=0）** 和 **decode（past_len>0）** 两个阶段：

```
输入:
  inputs_embeds           [batch, seq_len, hidden_size]             float16
  past_key_values_0..N    [batch, 2, num_kv_heads, past, head_dim]  float16
  rope_rotary_cos_sin     [batch, max_pos, rotary_dim]     float32
  context_lengths         [batch]                          int32
  kvcache_start_index     [batch]                          int32
  last_token_ids          [batch, 1]                       int64

输出:
  logits                  [batch, seq_len, vocab_size]              float32
  present_key_values_0..N [batch, 2, num_kv_heads, past+seq, dim]  float16
```

混合（Mamba）模型的额外 I/O：

```
额外输入: conv_state_0..M [batch, conv_dim, conv_kernel-1]   float16
           ssm_state_0..M  [batch, num_heads, head_dim, ssm_state] float16
额外输出: present_conv_0..M, present_ssm_0..M
```

### 2.4 支持的量化格式

| 格式 | 导出器行为 |
|------|-----------|
| FP16/BF16 | 直接加载张量，导出 FP16/BF16 图权重 |
| FP8 / MXFP8 | 加载量化的权重和缩放因子 |
| NVFP4 / FP4 | 将低位浮点检查点张量重打包为自定义操作格式 |
| INT4 AWQ / ModelOpt AWQ | 解释 AWQ 布局变体，发出预期的打包张量布局 |
| INT4 GPTQ | 直接加载支持的 GPTQ INT4 检查点 |
| INT8 SmoothQuant | 保留量化线性层所需的激活/权重缩放元数据 |
| 混合精度 | 应用检查点元数据中的逐层覆盖 |

### 2.5 模型类型分发

当前支持的注册模型类型：

| 系列 | 模型类型 | 模块 |
|------|---------|------|
| **默认** | 所有未注册的 decoder-only | `models/default/modeling_default.py` |
| **Gemma4** | `gemma4`, `gemma4_text`, `gemma4_unified`, `gemma4_unified_text`, `gemma4_assistant` | `models/gemma4/` |
| **Nemotron-H** | `nemotron_h`, `NemotronH_Nano_VL_V2`, `NemotronH_Nano_Omni_Reasoning_V3` | `models/nemotron_h/` |
| **Qwen3.5** | `qwen3_5_text`, `qwen3_5_moe`, `qwen3_5_moe_text` | `models/qwen3_5/`, `models/qwen3_5_moe/` |
| **Qwen3 MoE** | `qwen3_moe` | `models/qwen3_moe/` |
| **Qwen3 ASR** | `qwen3_asr`, `qwen3_asr_thinker` | `models/qwen3_asr/` |
| **Qwen3 Omni** | `qwen3_omni`, `qwen3_omni_thinker`, `qwen3_omni_text`, `qwen3_omni_moe_text`, `qwen3_omni_moe_talker` | `models/qwen3_omni/` |
| **Qwen3 Omni Next** | `qwen3_omni_next`, `qwen3_omni_next_thinker`, `qwen3_omni_next_text`, `qwen3_omni_next_text_moe`, `qwen3_omni_next_talker_text` | `models/qwen3_omni_next/` |
| **Qwen3 TTS** | TTS 系列（含 speaker/speech-tokenizer clone encoders） | `models/qwen3_tts/` |
| **DiffusionGemma** | `diffusion_gemma`, `diffusion_gemma_text`, `diffusiongemma` | `models/diffusion_gemma/` |
| **Cosmos3 Edge** | `cosmos3_edge`, `cosmos3_edge_text` | `models/cosmos3/`, `models/cosmos3_reasoner/` |
| **Nemotron 3.5 ASR** | Nemotron3.5-ASR 系列 | `models/nemotron3_5_asr/` |
| **推测解码** | EAGLE3 draft, MTP draft, DFlash draft, DSpark draft | `models/eagle3/`, `models/dflash/`, `models/dspark/` |

> **v0.10.0 新增模型**：DiffusionGemma（块扩散生成）、Cosmos3 Edge（世界模型/策略）、Qwen3-Omni-Next（新一代 Omni）、Nemotron 3.5 ASR（语音识别）、DSpark draft（推测解码）、Qwen3-TTS 克隆编码器、Nemotron-H MTP、Qwen3.5-MoE MTP。

> 注：上表为顶层 LLM `model_type` 注册项。`qwen2_5_vl/`、`qwen3_vl/`、`nemotron_omni/`、`internvl3/`、`internvl3_5/`、`phi4mm/`、`alpamayo/` 等目录实现视觉/音频/动作编码器组件，由 export orchestrator 按组件类型调用，而非通过 `AutoModel` 的 `model_type` 分发。

### 2.6 ONNX-less 直接引擎构建（实验性）

v0.10.0 引入**实验性 ONNX-less Builder**（`experimental/builder/`），跳过 ONNX 图直接由检查点编译 TRT 引擎：

```
checkpoint
  -> model-specific 配置和权重转换
  -> NetworkModule
  -> 符号 Tensor + F.* 操作（ops.functional）
  -> TensorRT INetworkDefinition
  -> optimization profiles + 序列化引擎
  -> model-specific 运行时 artifacts
```

| 层次 | 主要文件 | 职责 |
|---|---|---|
| CLI 编排 | `cli.py` | 解析组件，展开推测解码 base/draft 构建，一次性加载插件 |
| 构建驱动 | `core/builder.py` | 创建强类型 TRT 网络，绑定检查点元数据，配置 profiles，序列化引擎 |
| 检查点契约 | `core/config.py`, `core/quantization.py`, `core/weights.py` | 解析模型/量化元数据，流式 safetensors 访问 |
| 模型注册表 | `models/registry.py` | 将 `model_type` + 组件映射到具体 NetworkModule |
| 公共建模 API | `ops/tensor.py`, `ops/module.py`, `ops/functional/` | PyTorch 风格符号 Tensor + 语义操作 |
| TRT 降级 | `ops/backend.py` | 拥有所有 `INetworkDefinition` 调用、插件查找、插件字段编码 |
| 运行时 artifacts | `core/artifacts/` | 写入 configs、tokenizer、chat templates、外部权重清单 |

**模块所有权边界**：

- `Module` — 嵌套模型层（attention、MLP、RMSNorm），`__init__` 中构建子模块，结构类似 HF Transformers
- `NetworkModule` — 恰好一个运行时组件 + 一个 TRT 网络，`input_tensors` 声明引擎输入，`forward` 返回命名张量
- `BuildContext` + `ContextVar`（`ops/scope.py`）— 在模块执行期间提供活动 `Net` 上下文
- 模型代码绝不直接调用 TensorRT；语义 → TRT 的边界唯一存在于 `ops/backend.py`

操作调用路径示例：`F.attention → functional._operation.operation("attention", ...) → Net.operation → AttentionPlugin → add_plugin_v3`。

### 2.7 LoRA 集成

```
基础 ONNX 导出
    │
    ├─ tensorrt_edgellm-insert-lora  → 图插入：向支持线性投影添加 LoRA 输入/运行时钩子
    ├─ tensorrt_edgellm-process-lora → 适配器处理：将 LoRA 张量转换为运行时布局
    └─ tensorrt_edgellm-merge-lora   → 静态合并：量化前合并 LoRA 适配器权重
```

---

## 3. Stage 2: C++ 引擎构建器

### 3.1 定位

引擎构建器是流水线的**第二阶段**，将 ONNX 模型编译为针对边缘部署优化的 TensorRT 引擎。

### 3.2 构建器架构

```
cpp/builder/
├── llmBuilder.{h,cpp}       → LLM 构建器（主入口）
├── visualBuilder.{h,cpp}    → 视觉编码器构建器
├── audioBuilder.{h,cpp}     → 音频编码器构建器
├── actionBuilder.{h,cpp}    → 动作/扩散模型构建器
└── builderUtils.{h,cpp}     → 共享工具
```

### 3.3 8 阶段构建流程

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        Engine Builder 流水线                            │
├─────────────────────────────────────────────────────────────────────────┤
│  1. 插件加载       → 加载自定义 TRT 插件（attention/quant/moe/mamba）   │
│  2. 配置解析       → 解析 config.json 提取模型参数                      │
│  3. 网络创建       → 创建强类型 TensorRT 网络                           │
│  4. 模型类型检测   → 识别架构（标准/EAGLE/MTP/DFlash/VLM/LoRA）         │
│  5. ONNX 解析      → 解析 ONNX，填充 TRT 网络                          │
│  6. 优化配置       → 双阶段 profiles（上下文 prefill + 生成 decode）    │
│  7. 引擎编译       → buildSerializedNetwork() 编译引擎                  │
│  8. 文件管理       → 复制/生成运行时文件（config, tokenizer, 映射）    │
└─────────────────────────────────────────────────────────────────────────┘
```

### 3.4 LLM 构建器子类型

| 类型 | 优化方法 | 输出文件 |
|------|---------|---------|
| **标准 LLM** | `setupVanillaProfiles()` | `llm.engine`, `config.json`, tokenizer |
| **EAGLE 基础** | `setupSpecDecodeProfiles()` | `eagle_base.engine`, `base_config.json` |
| **EAGLE Draft** | `setupSpecDecodeProfiles()` | `eagle_draft.engine`, `draft_config.json`, `d2t.safetensors` |
| **MTP 基础/Draft** | `setupSpecDecodeProfiles()` | 同上模式 |
| **DFlash Draft** | `setupDFlashDraftProfiles()` | 引擎 + 配置 |
| **VLM** | `setupVLMProfiles()` | 多模态输入配置 |
| **LoRA** | `setupLoraProfiles()` | 适配器权重矩阵配置 |

### 3.5 双阶段优化

```
阶段 1: 上下文 Profile (Prefill)
  ┌─ 目的: 处理输入提示和上下文
  ├─ 特点: 大序列长度，并行处理，内存密集
  └─ 批次: 小批次（受内存限制）

阶段 2: 生成 Profile (Decode)
  ┌─ 目的: 自回归 token 生成
  ├─ 特点: 单 token 生成，顺序处理，计算密集
  └─ 批次: 大批次（内存占用小）
```

### 3.6 直接引擎构建器（ONNX-less）

与 `llm_build` 并行的实验性构建路径 `experimental/builder/cli.py` 支持直接从检查点构建（无需 ONNX），每个组件构建 8 步生命周期：

1. `cli._resolve_build_selection` — 加载 BundleConfig，按 `model_type` 解析组件集
2. `cli._build_plan` — 每组件一个条目；推测解码请求将 LLM 条目展开为 target/base + draft
3. `cli._build` — 加载一次 `libNvInfer_edgellm_plugin.so`，逐组件调用 `_build_one`
4. `core.builder.build_engine` — 创建强类型 `INetworkDefinition` + `Weights` + `Net` 后端
5. `models.build_model` — 注册表解析具体 NetworkModule，调用 `NetworkModule.build`
6. `NetworkModule.build` — 声明输入、执行 forward、标记输出
7. `core.builder` — 创建组件专属 profiles，调用 `build_serialized_network`
8. 模型专属 artifact writer — 生成运行时 config + 权重清单

文本类组件仍使用 context/generation 双 profiles；视觉、音频、Code2Wav、动作组件使用各自专属 profiles。大尺寸量化扩展权重（INT4 GEMM qweights、NVFP4 MoE 缓冲区）作为静态 TRT 网络输入，由 C++ `ExternalWeightManager` 在加载时映射转换。

### 3.7 视觉编码器构建器

支持的视觉架构：

| 架构 | Profile 方法 | 特点 |
|------|-------------|------|
| Qwen2/2.5/3-VL | `setupQwenViTProfile()` | 动态图像补丁，4x 空间合并 |
| InternVL | `setupInternPhi4ViTProfile()` | 0.5 降采样，tokens 为 256 的倍数 |
| Phi-4-multimodal | `setupInternPhi4ViTProfile()` | 0.5 降采样，固定图像大小 |

---

## 4. Stage 3: C++ 运行时推理

### 4.1 运行时架构层次

```
cpp/runtime/
├── llmInferenceRuntime.{h,cpp}           ★ 统一 LLM 推理入口
├── qwen3OmniTTSRuntime.{h,cpp}           ★ Qwen3-Omni / TTS 音频生成运行时
├── exec/
│   ├── engineExecutor.{h,cpp}            — TRT 引擎执行包装器
│   ├── tensorMap.{h,cpp}                 — 张量绑定映射
│   └── tensorRegistry.{h,cpp}            — 张量注册表
├── decoding/
│   ├── decoderRegistry.{h,cpp}           — 解码策略注册表
│   ├── decodingStrategy.h                — 策略接口（虚基类）
│   ├── vanillaDecoder.{h,cpp}            — 标准自回归解码
│   ├── eagleDecoder.{h,cpp}              — EAGLE 推测解码
│   ├── mtpDecoder.{h,cpp}                — MTP 推测解码
│   ├── dflashDecoder.{h,cpp}             — DFlash 推测解码
│   ├── gemma4MTPDecoder.{h,cpp}          — Gemma4 MTP 解码
│   ├── decoderUtils.{h,cpp}              — 解码工具
│   ├── dflashDecodeUtils.{h,cpp}         — DFlash 工具
│   └── logitBias.{h,cpp}                 — Logit 偏置
├── config/
│   ├── deploymentConfig.{h,cpp}          — 部署配置
│   ├── inferenceDims.{h,cpp}             — 推理维度
│   ├── inferencePhase.h                  — 推理阶段枚举
│   └── llmEngineConfig.{h,cpp}           — 引擎配置
├── multiDevice/                          — ★ v0.10.0 多设备张量并行
│   ├── collectiveGroup.{h,cpp}           —   集合通信组抽象
│   ├── ncclCollectiveBackend.{h,cpp}     —   NCCL 后端
│   ├── parallelConfig.{h,cpp}            —   并行配置（TP 世界大小/rank）
│   ├── tensorParallelPluginResources.{h,cpp} — 张量并行插件资源
│   ├── multiDevicePluginCommRegistry.{h,cpp} — 多设备插件通信注册表
│   ├── multiDevicePluginResourceFactory.{h,cpp} — 插件资源工厂
│   └── backends/nccl/tensorParallelNcclResources.{h,cpp} — NCCL TP 资源
├── contextCacheRequest.{h,cpp}           — ★ v0.10.0 上下文缓存请求
├── state/
│   ├── decodingInferenceContext.{h,cpp}  — 解码上下文（每个请求）
│   ├── sharedResources.{h,cpp}           — 共享资源（KV cache, RoPE, LoRA）
│   ├── pipelineIO.{h,cpp}                — 流水线 I/O 张量
│   ├── externalWeightManager.{h,cpp}     — 外部权重管理
│   ├── loraManager.{h,cpp}              — LoRA 管理器
│   ├── ropeCache.{h,cpp}                 — RoPE 缓存
│   └── systemPromptKVCache.h             — 系统提示 KV 缓存
├── preprocess/
│   ├── embeddingPreprocessor.{h,cpp}     — 嵌入查找预处理
│   ├── gemma4EmbeddingPreprocessor.{h,cpp} — Gemma4 PLE 预处理
│   └── stepPreparer.{h,cpp}              — 步骤准备器
├── kvCacheManager.{h,cpp}                — KV 缓存管理器
├── hybridCacheManager.{h,cpp}            — 混合（Mamba）缓存管理器
├── mambaCacheManager.{h,cpp}             — Mamba SSM 缓存
├── streaming.{h,cpp}                     — 流式输出
├── features/deepstackBinding.{h,cpp}     — Deepstack 绑定
├── audioLoader.{h,cpp}                   — 音频输入加载
├── audioUtils.{h,cpp}                    — 音频预处理工具
├── melSpectrogram.{h,cpp}                — 梅尔频谱计算
├── imageUtils.{h,cpp}                    — 图像 I/O 与预处理
└── debug/layerDebugger.h                 — 逐层调试工具
```

### 4.2 LLMInferenceRuntime 设计

`LLMInferenceRuntime` 是**统一的推理运行时**，通过**可插拔的 `DecodingStrategy` 层**支持标准和推测解码。

#### 4.2.1 两种构造模式

```cpp
// 模式 1: Vanilla（无 draft 模型）
LLMInferenceRuntime(engineDir, multimodalEngineDir, loraWeightsMap, stream);

// 模式 2: 推测解码（有 draft 模型）
LLMInferenceRuntime(engineDir, multimodalEngineDir, loraWeightsMap,
                    draftingConfig, stream);
```

#### 4.2.2 核心内部成员

```
LLMInferenceRuntime
├── mBaseExecutor          — 基础模型 EngineExecutor
├── mSharedResources       — 共享资源（KV cache, RoPE, LoRA）
├── mPipelineIO            — 流水线 I/O 张量
├── mBaseTensorMap         — 基础引擎绑定映射
├── mDecoderRegistry       — 解码策略注册表（★7 种策略）
├── mStepPreparer          — 步骤预处理
├── mEmbeddingPre          — 嵌入查找预处理
├── mGemma4Ple             — Gemma4 PLE token-identity 预处理
├── mDeepstack             — Deepstack embedding 绑定（可选）
├── mLogitBias             — 运行时 logit 偏置资源
├── mContextCache          — ★v0.10.0 ContextCacheCoordinator（跨请求 KV 复用）
├── mVisionRunner          — 视觉多模态运行器（可选）
├── mAudioRunner           — 音频多模态运行器（可选）
├── mActionRunner          — 动作/扩散运行器（可选，Alpamayo1 / Cosmos3 Policy）
├── mTokenizer             — 分词器
├── mSystemPromptKVCacheBase — 系统提示 KV 缓存
├── mEmbedding             — 嵌入表 [vocabSize, hiddenSize]
├── mHiddenStatesRegistry  — Thinker hidden-states 门户（Qwen3-Omni Talker / 未来 MTP）
└── logprobs / sampling / batch-eviction 张量 — 一次性分配的 GPU/CPU 工作区
```

> **v0.10.0 构造器签名**：两个构造函数均新增 `ContextCacheConfig const& contextCacheConfig = {}` 与 `checkpointDir` 参数；`handleRequest()` 增加 `ContextCacheRequest` 支持，`runBaseModelPrefill` / `performBatchEvict` 等核心流程均接入上下文缓存协调器，并暴露 `getContextCacheMetrics()`。同时 `handleRequest()` 现在会防御性地拒绝重叠调用（单线程假设下防错用）。

### 4.3 解码策略层次

```
DecodingStrategy（虚基类）
├── isSpeculative()
├── decodeStep()
├── captureCudaGraphs()
├── getRequiredContextMemorySize()
└── setContextMemory()

实现（★v0.10.0 新增 DSpark / BlockDiffusion）：
├── VanillaDecoder        — 标准自回归（1 token/步）
├── EagleDecoder          — EAGLE3 树形推测解码
├── MTPDecoder            — Qwen3.5 MTP 推测解码
├── DFlashDecoder         — DFlash 推测解码
├── Gemma4MTPDecoder      — Gemma4 MTP 推测解码
├── DSparkDecoder         — ★v0.10.0 DSpark 推测解码
└── BlockDiffusionDecoder — ★v0.10.0 块扩散生成解码（DiffusionGemma）
```

### 4.4 标准推理流程（Vanilla Decoding）

```
handleRequest(request, response)
  │
  ├─ 0. ★v0.10.0 重叠调用防护 + ContextCacheRequest 解析
  │
  ├─ 1. validateRequestConfig()          — 验证请求参数
  │
  ├─ 2. multiModalRuntimePreprocess()    — 多模态预处理（图像/音频）
  │
  ├─ 3. setUpForPrefillExecution()       — 准备 prefill 执行
  │
  ├─ 4. runBaseModelPrefill()            ★ PHASE 1: Prefill
  │   ├─ ★v0.10.0 上下文缓存命中检查 → 命中则跳过 prefill，直接恢复 KV
  │   ├─ 准备输入 embeddings
  │   ├─ 上下文 Profile 执行 TRT 引擎
  │   ├─ KV 缓存填充
  │   └─ 采样第一个 token
  │
  ├─ 5. 生成循环（PHASE 2: Decode）
  │   ├─ 生成 Profile 执行 TRT 引擎
  │   ├─ 更新 KV 缓存
  │   ├─ 采样下一个 token（greedy/top-k/top-p/temperature）
  │   └─ 检查停止条件
  │
  ├─ 6. performBatchEvict()              — 批次清理（★支持分页页表模式）
  │
  └─ 7. 返回 response                    — 输出文本/logprobs
```

### 4.5 推测解码流程（EAGLE 示例）

```
PHASE 1: 基础模型 Prefill
  ┌─ 标准 prefill → 基础 KV 缓存 + hidden states

PHASE 2: EAGLE 推测循环
  ├─ [第一轮] Draft prefill：使用基础 hidden states
  ├─ [后续] Draft accept token 操作
  │
  ├─ Draft 树构建:
  │   ├─ Draft batch proposal → TRT 引擎
  │   ├─ Top-K 选择候选 token
  │   ├─ 更新 draft KV 缓存
  │   └─ 重复直到树完成
  │
  ├─ 基础树验证:
  │   └─ 并行处理整个 draft 树 → 生成 logits
  │
  ├─ EAGLE Accept 算法:
  │   ├─ 基础模型 top-1 始终被选中
  │   ├─ Draft token 仅当其匹配基础预测时才接受
  │   └─ 不匹配时拒绝剩余 token
  │
  └─ 迭代直到停止条件
```

### 4.6 流式输出设计

流式系统在 `cpp/runtime/streaming.{h,cpp}` 中实现：

```
StreamChannel（每个 slot 的通道）
├─ push() / finish() — 生产者 API（私有，friend 函数可访问）
├─ consume() / tryPop() / waitPop() — 消费者 API
├─ cancel() — 取消（原子操作，任何线程）
└─ 内部: mutex + condition_variable + deque<StreamChunk>

每个迭代的 5 个钩子点:
  1. M5 提交验证
  2. 设置（prefill 后）
  3. Post-prefill 发射
  4. 每次迭代前
  5. performBatchEvict 中清理
```

### 4.7 特殊运行时

#### Qwen3-Omni / TTS 音频生成运行时

`cpp/runtime/qwen3OmniTTSRuntime.{h,cpp}` 是**独立的音频生成运行时**，与 `LLMInferenceRuntime` 并列，负责 Qwen3-Omni 和 Qwen3-TTS 的语音合成流程：

```
Qwen3OmniTTSRuntime
├── Talker LLM         — 自回归生成 codec tokens
├── CodePredictor LLM  — 每层 codebook 的多层 RVQ 码预测
├── MLP text_projection — Thinker embed → Talker embed
└── 可选 streaming callback — 逐段发射 RVQ codes
```

生命周期上，Thinker（`LLMInferenceRuntime`）通过 `getBaseModelHiddenStates()` / `getBaseModelPrefillLength()` 暴露 hidden states，TTS runtime 读取后完成 MLP 投影 → Talker → CodePredictor → RVQ codes。Code2Wav vocoding 在 example/HLAPI 层完成，不内嵌在 runtime 中。

#### 动作/扩散头运行器

`cpp/action/alpamayo1ActionRunner.{h,cpp}` 为 `LLMInferenceRuntime` 提供可选的 `mActionRunner`：

- 输入：LLM 输出的 action tokens / embeddings
- 输出：flow-matching 扩散轨迹生成的动作序列
- 通过 `setActionNoiseSeed()` 控制扩散噪声

---

## 5. 关键 C++ 子系统和内核

### 5.1 子系统一览

| 子系统 | 位置 | 职责 |
|--------|------|------|
| **Common** | `cpp/common/` | RAII Tensor 抽象, 日志, CUDA 宏, 文件工具, 哈希, UTF-8, Safetensors |
| **Kernels** | `cpp/kernels/` | FMHA V2 (context+decode), RoPE, MoE, Mamba, EAGLE/DFlash/DSpark, 嵌入, 预处理, INT4 GEMM, 权重转换 |
| **Plugins** | `cpp/plugins/` | TRT 自定义插件: Attention, MoE, INT4 GEMM (V1 + ★V2 CuteDsl), NVFP4, NVFP4-A16, Mamba, GDN, AllReduce, VIT Attention |
| **Tokenizer** | `cpp/tokenizer/` | HuggingFace 兼容分词 (BPE), 特殊 token, 预处理 |
| **Multimodal** | `cpp/multimodal/` | 视觉/音频 Transformer 运行器：Qwen-VL / Qwen2.5-VL / Qwen3-VL、InternVL3/3.5、Phi-4-multimodal、Nemotron-Omni、Gemma4 unified vision/audio、Cosmos3 Edge ViT、Code2Wav、Clone encoder（★v0.10.0） |
| **Sampler** | `cpp/sampler/` | GPU token 采样 (greedy, top-k, top-p, temperature) + ★DiffusionGemma 采样（`sampler/diffusionGemma/`） |
| **Profiling** | `cpp/profiling/` | 性能指标和计时器 |
| **Action** | `cpp/action/` | 动作/扩散模型推理（Alpamayo1 + ★Cosmos3 Policy） |

### 5.2 FMHA 内核

> **v0.10.0 重大重构**：FMHA 内核从「预编译 cubin（每 SM 架构静态链接）」迁移到 **CUTEDSL 模块运行时加载**方案。旧的 `cubin/` 预编译文件与 `contextFMHARunner` 已全部移除，由 `cuteDslFMHAV2Runner` + `cuteDslModuleLoader` 替代（模块由 `kernelSrcs/fmha_v2_cutedsl/fmha.py` 生成，通过 Docker 打包 tar 球）：

```
cpp/kernels/contextAttentionKernels/
├── cuteDslFMHAV2Runner.{h,cpp}       — ★ FMHA V2 运行器
├── cuteDslFmhaParams.h               — FMHA 参数结构
├── cuteDslTensorDescriptors.h        — Tensor 描述符
└── attentionScaleUtils.h             — 注意力缩放工具

cpp/kernels/
├── cuteDslModuleLoader.{h,cpp}       — ★ CUTEDSL 模块加载器（sm110/sm120 按需加载）
├── decodeAttentionKernels/           — 解码阶段 FMHA
├── kvCacheUtilKernels/               — KV 缓存工具
└── gdnKernels/gdnTreeChunkKernels    — ★ GDN 树块内核
```

### 5.3 MoE 内核

| 位置 | 描述 |
|------|------|
| `cpp/kernels/moe/f16_cutedsl/` | FP16 MoE CUTEDSL |
| `cpp/kernels/moe/nvfp4_cutedsl/` | NVFP4 MoE CUTEDSL |
| `cpp/kernels/moe/fp4SupportKernels/` | FP4 支持内核 |
| `cpp/kernels/moe/moe_marlin/` | MoE Marlin 内核（★含 sm80 bf16/fe2m1 + fe2m1 权重） |

### 5.4 权重转换内核（★v0.10.0）

新增 `cpp/kernels/weightsTransform/`，统一处理检查点权重到运行时布局的转换：

| 位置 | 描述 |
|------|------|
| `fp16/linear/fp16LayoutConvert` | FP16 线性层布局转换 |
| `fp16/moe/fp16MoeAssemble` | FP16 MoE 专家权重组装 |
| `int4/groupwiseGemm/v1/int4PluginV1Repack` | INT4 插件 V1 重打包 |
| `int4/groupwiseGemm/v2/int4CuteDslRepack` | INT4 CuteDsl 重打包（V2 插件） |
| `int4/moe/gptqMarlin/gptqMarlinRepack` | GPTQ Marlin 重打包 + 缩放重打包 |
| `nvfp4/moe/common/` | NVFP4 MoE 权重/缩放转换 |
| `nvfp4/moe/sm110|sm120/` | 按 SM 的 NVFP4 MoE 插件转换 |

---

## 6. 端到端流水线流程图

```
┌─────────────────────────────────────────────────────────────────────┐
│                      1. HuggingFace 检查点                          │
│           (config.json + *.safetensors + tokenizer)                │
└──────────────────────┬──────────────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────────────┐
│             2. 量化（可选 — 独立阶段）                               │
│   tensorrt_edgellm.quantization                                    │
│   ├─ FP16 → FP8 / NVFP4 / INT4 AWQ / INT8 SQ                      │
│   └─ 输出: 量化的 safetensors + hf_quant_config.json               │
└──────────────────────┬──────────────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────────────┐
│         3. 引擎构建 — 两条路径                                      │
│                                                                    │
│  ┌─ A) Python ONNX 导出 (tensorrt_edgellm) ──────────────┐        │
│  │   tensorrt_edgellm-export <model_dir> <onnx_out>       │        │
│  │   ┌────────────┐ ┌────────────┐ ┌────────────┐        │        │
│  │   │ LLM 主干   │ │ 视觉编码器 │ │ 音频编码器 │        │        │
│  │   │ model.onnx │ │ model.onnx │ │ model.onnx │        │        │
│  │   └────────────┘ └────────────┘ └────────────┘        │        │
│  │   侧车: config/tokenizer/embedding/chat_template      │        │
│  └───────────────┬───────────────────────────────────────┘        │
│                  ▼                                                 │
│  ┌─ B) ★v0.10.0 ONNX-less 直接构建 (experimental/builder) ──┐    │
│  │   检查点 → NetworkModule → 符号 Tensor → INetworkDefinition   │    │
│  │   → profiles → 序列化引擎 + 运行时 artifacts                  │    │
│  └───────────────┬───────────────────────────────────────┘        │
└──────────────────┼────────────────────────────────────────────────┘
                   ▼
┌─────────────────────────────────────────────────────────────────────┐
│             4. C++ 引擎构建 (llm_build / visual_build)             │
│                                                                    │
│   llm_build --onnxDir=<onnx> --engineDir=<engine>                  │
│            --maxBatchSize=1 --maxInputLen=1024                     │
│            --maxKVCacheCapacity=4096                                │
│                                                                    │
│   visual_build --onnxDir=<vi_onnx> --engineDir=<vi_engine>         │
│               --minImageTokens=128 --maxImageTokens=512            │
│                                                                    │
│   输出: *.engine + config.json + tokenizer 文件                    │
│   （★A 路径也可被 experimental/builder 的产物替代）                 │
└──────────────────────┬──────────────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────────────┐
│                  5. C++ 运行时推理 (llm_inference)                 │
│                                                                    │
│   LLMInferenceRuntime runtime(engineDir, viEngineDir,              │
│                                loraWeightsMap, stream);            │
│   ★ v0.10.0: 额外可传 contextCacheConfig + checkpointDir           │
│   ★ v0.10.0: 多设备模式（NCCL 张量并行，TP 世界大小/rank）         │
│                                                                    │
│   // 标准 LLM / VLM / ASR / Omni 文本推理                          │
│   LLMInferenceRuntime runtime(engineDir, viEngineDir,              │
│                                loraWeightsMap, stream);            │
│   handleRequest(request, response, stream);                        │
│                                                                    │
│   // Qwen3-Omni / TTS 语音合成                                     │
│   Qwen3OmniTTSRuntime ttsRuntime(talkerDir, cpDir, tokenizerDir,   │
│                                   stream);                         │
│   ttsRuntime.generateAudio(request, response, stream);             │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 7. 推测解码模式对比

| 方面 | EAGLE3 | MTP (Qwen3.5) | DFlash | Gemma4 MTP | **DSpark** ★v0.10.0 | **BlockDiffusion** ★v0.10.0 |
|------|--------|---------------|--------|------------|------|------|
| **策略** | 树形 speculation | 多 token 预测 | 块状 speculation | 配对联调 | Spark 推测解码 | 块扩散生成 |
| **Draft 模型** | 独立 EAGLE draft | 独立 MTP draft | DFlash draft | 共享 KV assistant | DSpark draft | 无（扩散模型） |
| **验证** | 基础模型验证树 | 基础模型验证序列 | 目标层验证 | 目标层验证链 | 目标验证 | 扩散采样验证 |
| **输入** | hidden states + tree attn | hidden states | target hidden + delta | assistant hidden + target KV | 专用 draft 输入 | latent/条件输入 |
| **预处理** | draft prefill (首轮) | draft prefill | draft prefill | 无（共享 KV） | draft prefill | denoise 步进 |
| **KV 缓存** | 独立 draft KV | 独立 draft KV | 独立 draft KV | 共享目标 KV | 独立 draft KV | 专用缓存 |
| **文件** | `d2t.safetensors` | 标准 ONNX | 无特殊映射 | `kv_sharing_map` | 标准 ONNX | 标准 ONNX |

> **v0.10.0 解码策略枚举**（`decodingStrategy.h`）：`kVanilla, kEAGLE, kMTP, kDFlash, kGemma4MTP, kDSpark, kBlockDiffusion` — 共 7 种策略。另新增 `BatchCompactionMode`（`kLegacyPhysicalKv` / `kManagedPageRows`），控制批次清理时 KV 的物理压缩 vs 仅页表槽位元数据迁移（配合分页 KV 缓存）。

---

## 8. 文件组织结构

```
TensorRT-Edge-LLM/
│
├── cpp/                                    # C++ 代码
│   ├── CMakeLists.txt                      # 主构建文件
│   ├── builder/                            # 引擎构建器
│   │   ├── llmBuilder.{h,cpp}              #   LLM 构建器
│   │   ├── visualBuilder.{h,cpp}           #   视觉构建器
│   │   ├── audioBuilder.{h,cpp}            #   音频构建器
│   │   ├── actionBuilder.{h,cpp}           #   动作构建器
│   │   └── builderUtils.{h,cpp}            #   工具
│   ├── runtime/                            # 运行时推理
│   │   ├── llmInferenceRuntime.{h,cpp}     #   ★ 统一入口
│   │   ├── exec/                           #   引擎执行
│   │   ├── decoding/                       #   解码策略
│   │   ├── config/                         #   配置
│   │   ├── state/                          #   运行时状态（含 contextCache/ 子目录）
│   │   ├── preprocess/                     #   预处理
│   │   ├── streaming.{h,cpp}               #   流式输出
│   │   ├── features/                       #   特性绑定
│   │   ├── multiDevice/                    #   ★v0.10.0 多设备张量并行（NCCL）
│   │   ├── weight/                         #   ★v0.10.0 检查点权重读取/组装
│   │   └── contextCacheRequest.{h,cpp}     #   ★v0.10.0 上下文缓存请求
│   ├── kernels/                            # CUDA 内核
│   │   ├── contextAttentionKernels/        #   FMHA V2（CUTEDSL 运行时加载）
│   │   ├── decodeAttentionKernels/         #   Decode FMHA
│   │   ├── moe/                            #   MoE 内核（含 Marlin）
│   │   ├── speculative/                    #   推测解码内核（EAGLE/DFlash/DSpark）
│   │   ├── mamba/                          #   Mamba 内核
│   │   ├── gdnKernels/                     #   Gated DeltaNet 内核
│   │   ├── weightsTransform/               #   ★v0.10.0 权重转换内核
│   │   └── cuteDslModuleLoader.{h,cpp}     #   ★v0.10.0 CUTEDSL 模块加载器
│   ├── plugins/                            # TRT 自定义插件
│   │   ├── attentionPlugin/                #   Attention 插件
│   │   ├── int4GroupwiseGemmPlugin/        #   INT4 GEMM 插件（V1）
│   │   ├── int4GroupwiseGemmPluginV2/      #   ★v0.10.0 INT4 GEMM V2（CuteDsl）
│   │   ├── nvfp4MoePlugin/                 #   NVFP4 MoE 插件
│   │   ├── nvfp4A16GemmPlugin/             #   ★v0.10.0 NVFP4-A16 GEMM 插件
│   │   ├── nvfp4A16MoePlugin/              #   ★v0.10.0 NVFP4-A16 MoE 插件
│   │   ├── mamba/                          #   Mamba 插件
│   │   └── ...
│   ├── common/                             # 公共工具
│   ├── tokenizer/                          # 分词器
│   ├── multimodal/                         # 多模态（含 ★Cosmos3 Edge ViT / CloneEncoder）
│   ├── sampler/                            # GPU 采样（含 ★DiffusionGemma）
│   └── profiling/                          # 性能分析
│
├── tensorrt_edgellm/                       # Python 导出包
│   ├── __init__.py                         #   包入口 + 模型注册
│   ├── model.py                            #   AutoModel 工厂
│   ├── config.py                           #   ModelConfig / QuantConfig
│   ├── scripts/                            #   CLI 入口
│   │   ├── export.py                       #     ONNX 导出协调器
│   │   ├── quantize.py                     #     量化
│   │   ├── insert_lora.py                  #     LoRA 插入
│   │   └── ...
│   ├── models/                             #   模型实现
│   │   ├── default/modeling_default.py     #     基类 CausalLM
│   │   ├── alpamayo/                       #     Alpamayo 动作专家 (flow-matching diffusion head)
│   │   ├── cosmos3/ + cosmos3_reasoner/    #     ★v0.10.0 Cosmos3 Edge（世界模型/策略）
│   │   ├── diffusion_gemma/                #     ★v0.10.0 DiffusionGemma（块扩散）
│   │   ├── dspark/                         #     ★v0.10.0 DSpark Draft
│   │   ├── nemotron3_5_asr/                #     ★v0.10.0 Nemotron 3.5 ASR
│   │   ├── qwen2_5_vl/                     #     Qwen2.5-VL 视觉编码器 + LLM
│   │   ├── qwen3_5/                        #     Qwen3.5 系列
│   │   ├── qwen3_5_moe/                    #     Qwen3.5 hybrid sparse MoE（★含 MTP）
│   │   ├── qwen3_moe/                      #     Qwen3 MoE
│   │   ├── qwen3_vl/                       #     Qwen3 VL
│   │   ├── qwen3_omni/                     #     Qwen3 Omni
│   │   ├── qwen3_omni_next/                #     ★v0.10.0 Qwen3-Omni-Next
│   │   ├── qwen3_asr/                      #     Qwen3 ASR
│   │   ├── qwen3_tts/                      #     Qwen3 TTS (Talker + CodePredictor + Code2Wav + ★clone encoders)
│   │   ├── gemma4/                         #     Gemma4 系列
│   │   ├── nemotron_h/                     #     Nemotron-H（★含 MTP）
│   │   ├── nemotron_omni/                  #     Nemotron-Omni (RADIO + Parakeet + NemotronH)
│   │   ├── phi4mm/                         #     Phi-4 Multimodal
│   │   ├── internvl3/                      #     InternVL3
│   │   ├── internvl3_5/                    #     InternVL3.5
│   │   ├── eagle3/                         #     EAGLE3 Draft
│   │   ├── dflash/                         #     DFlash Draft
│   │   ├── ops.py                          #     共享自定义操作
│   │   └── linear.py                       #     共享线性层
│   ├── onnx/                               #   ONNX 导出引擎
│   │   ├── export.py                       #     导出函数
│   │   ├── export_encoder.py               #     编码器导出
│   │   ├── onnx_custom_schemas.py          #     ONNX 自定义模式
│   │   └── dynamo_translations.py          #     Dynamo 翻译
│   ├── checkpoint/                         #   检查点加载
│   │   ├── loader.py                       #     权重加载
│   │   ├── repacking.py                    #     张量重打包
│   │   └── checkpoint_utils.py             #     配置加载 + 侧车写入
│   ├── quantization/                       #   量化
│   │   ├── quantize.py                     #     量化入口
│   │   ├── quantization_configs.py         #     量化配置
│   │   └── datasets/                       #     校准数据集
│   ├── lora/                               #   LoRA 支持
│   └── vocab_reduction/                    #   词汇缩减
│
├── experimental/                           # ★v0.10.0 实验性代码
│   ├── builder/                            #   ONNX-less 直接引擎构建器
│   │   ├── cli.py                          #     CLI 编排
│   │   ├── core/                           #     构建驱动 + 契约 + artifacts
│   │   ├── models/<family>/                #     各模型族 NetworkModule
│   │   ├── ops/                            #     符号 Tensor + 语义操作 + TRT 降级
│   │   └── weight_packing/                 #     INT4/NVFP4 权重打包
│   ├── server/                             #   实验性服务器（Anthropic 兼容、batching、媒体源）
│   └── models/                             #   实验性模型（Cosmos3、Nemotron3.5 ASR）
│
├── kernelSrcs/                             # ★v0.10.0 CUTEDSL 内核源码
│   ├── fmha_v2_cutedsl/fmha.py             #   FMHA V2 生成器
│   ├── gdn_cutedsl/                        #   GDN prefill（sm12x）
│   └── build_cutedsl_tarballs.sh           #   模块打包脚本
│
├── tests/                                  # 测试
│   ├── defs/                               #   集成测试（含 ★test_builder_pipeline, nemo_evaluator）
│   ├── python-unittests/                   #   Python 单元测试
│   ├── test_lists/                         #   YAML 测试参数表
│   └── nemo_eval/                          #   ★v0.10.0 NeMo 评估用例
│
├── unittests/                              # C++ 单元测试 (GTest)
│   ├── streamingTests.cpp                  #   流式测试
│   ├── contextCache/                       #   ★v0.10.0 上下文缓存测试
│   └── ...                                 #   ~50 测试文件
│
├── docs/                                   # 文档
│   └── source/developer_guide/
│       ├── software-design/                #   架构文档（含 ★onnxless-builder.md）
│       ├── models/                         #   ★模型文档（cosmos3, nemotron3_5_asr）
│       ├── getting-started/                #   快速开始（含 ★direct-engine-builder.md）
│       └── features/                       #   特性文档（system-prompt-cache → ★kv-cache-reuse）
│
├── cmake/                                  # CMake 模块
├── scripts/                                # 构建/测试脚本（含 ★nemo eval、库体积报告）
├── 3rdParty/                               # 第三方依赖
└── examples/                               # 示例代码
```

---

## 9. 关键设计决策总结

| 决策 | 选择 | 理由 |
|------|------|------|
| **模型导出方式** | 原生 PyTorch 实现（非 HF trace） | 稳定性 — 不依赖 transformers FX 图 |
| **导出格式** | ONNX（唯一格式）+ ★实验性 ONNX-less 直接构建 | 主路径走 ONNX；v0.10.0 实验性 builder 从 checkpoint 直接编译 |
| **量化位置** | 独立阶段（checkpoint 级） | 导出器和运行时共享统一检查点接口 |
| **解码架构** | 可插拔 `DecodingStrategy` 层（★7 策略） | 一次运行时，多种推测解码策略 |
| **KV 缓存** | Linear KV Cache（预分配）+ ★分页 KV 页表 | 传统路径预分配；v0.10.0 新增 `kvPageTable` 支持稀疏/复用 |
| **上下文缓存** | ★v0.10.0 `ContextCacheCoordinator`（跨请求 KV 复用） | 缓存命中请求跳过 prefill，取代旧 system-prompt-cache 机制 |
| **双阶段引擎** | 2 个优化 profiles 共享 1 个上下文 | 减少上下文切换开销 |
| **CUDA 图** | 选择性回退 | 性能加速 + 兼容性降级 |
| **流式** | 每个 slot 一个 `StreamChannel` | 零开销非流式路径，无锁消费者 |
| **多模态** | 独立的 Visual/Audio Runner | 解耦图像/音频处理与 LLM 推理 |
| **LoRA** | 运行时动态切换 | 减少引擎构建次数 |
| **多设备** | ★v0.10.0 NCCL 张量并行（`multiDevice/`） | 单机多 GPU 部署，插件级集合通信 |
| **FMHA 内核** | ★v0.10.0 CUTEDSL 运行时模块加载 | 取代静态 cubin，按 SM 架构按需加载，减小二进制 |

---

## 10. 数据流中的关键接口

### 10.1 Python → C++ 边界（ONNX + 侧车文件）

```
ONNX 文件:
  model.onnx / lora_model.onnx — 计算图

侧车文件:
  config.json      — 引擎构建配置
  tokenizer.json   — HuggingFace 分词器
  tokenizer_config.json — 分词器配置
  model.safetensors (embedding) — 嵌入表
  chat_template    — 聊天模板
  visual_enc_onnx/ — 视觉编码器 ONNX
  audio_onnx/      — 音频编码器 ONNX
```

### 10.2 C++ Builder → C++ Runtime 边界（引擎 + 运行时配置）

```
TensorRT 引擎:
  llm.engine        — 标准 LLM
  eagle_base.engine — EAGLE 基础
  eagle_draft.engine — EAGLE draft
  visual.engine     — 视觉编码器

运行时配置:
  config.json       — 运行时模型参数
  d2t.safetensors   — EAGLE3 draft→target 映射
  kv_sharing_map    — Gemma4 MTP KV 共享
```

### 10.3 C++ Runtime → 用户边界（API）

```cpp
// 请求结构
struct LLMGenerationRequest {
    std::vector<RequestSlot> requests;  // 每个槽位 = 一个对话
    int32_t maxGenerateLength;
    float temperature, topK, topP;
    std::string loraWeightsName;
    std::vector<StreamChannel> streamChannels;  // 可选流式通道
};

// 响应结构
struct LLMGenerationResponse {
    std::vector<std::string> outputTexts;
    std::vector<std::vector<Token>> outputTokens;
    std::vector<std::vector<LogprobsEntry>> logprobs;
};

// 调用
runtime.handleRequest(request, response, stream);
```

---

> **文档维护者**: 此文件由架构分析工具自动生成，建议在每次主要重构后更新。
