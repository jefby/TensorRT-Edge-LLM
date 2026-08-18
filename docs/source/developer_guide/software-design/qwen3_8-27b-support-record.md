# Qwen3.8-27B 支持记录

> **记录日期**: 2026-07-30
> **模型**: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)（阿里 Qwen）
> **支持状态**: ✅ **Day-0 支持**（v0.10.0 发布时即适配，无需新代码）

---

## 1. 官方支持证据

| 来源 | 内容 |
|---|---|
| **CHANGELOG 0.10.0** | 「Added **Day-0 support** for Qwen3.8-27B」（首条） |
| **README 最新动态** | 「[2026/08] TensorRT Edge-LLM 0.10.0 增加 Qwen3.8-27B 的 Day-0 支持」 |
| **支持矩阵** | `Qwen/Qwen3.8-27B` 列入「Qwen3.5 / Qwen3.6 / Qwen3.8」分组 |

---

## 2. 架构（config.json 实测）

| 字段 | 值 | 说明 |
|---|---|---|
| `model_type` | `qwen3_5` / `qwen3_5_text` | ✅ 已注册 → `Qwen3_5CausalLM` |
| `architectures` | `Qwen3_5ForConditionalGeneration` | 多模态条件生成 |
| 参数规模 | **27B dense**（无 MoE） | 非稀疏 |
| `hidden_size` | 5120 | |
| `num_hidden_layers` | 64 | |
| `num_attention_heads` | 24（KV heads: **4**） | GQA |
| `head_dim` | **256** | ✅ XQA head-dim 256 适配 |
| `intermediate_size` | 17408 | |
| `max_position_embeddings` | 262,144 | 上下文 262K |
| `vocab_size` | 248,320 | |
| `tie_word_embeddings` | False | |
| 模态 | Text + Image + Video（`language_model_only=False`） | ✅ 多模态 VLM |
| `vision_config` | `qwen3_5`，hidden 1152，depth 27 | ✅ 视觉编码器 |

**HF 仓库概况**：下载量 66.5 万+，点赞 1.1 万+，许可证 Apache-2.0。

---

## 3. 适配路径（无需新代码）

```
config.json model_type = qwen3_5 / qwen3_5_text
    │
    ├─ AutoModel.from_pretrained() → 注册表命中 Qwen3_5CausalLM
    ├─ ONNX 导出 → 文本主干 + 视觉编码器（VLM 自动分组件）
    ├─ llm_build → dual-profile 引擎（prefill + decode）
    ├─ visual_build → 视觉引擎
    └─ llm_inference → 标准推理
```

关键特性全覆盖：
- dense 27B（非 MoE）→ 标准 linear/attention 路径
- head_dim 256 → XQA 解码内核
- 多模态 → VLM 流水线（视觉编码器 + LLM）
- 262K 上下文 → 需注意 `maxKVCacheCapacity` 配置（KV 占用 = 64 层 × 4 KV heads × 256 head_dim）

---

## 4. 部署流程

```bash
# 1) 下载（BF16 约 54 GB；确认 HF 是否提供量化版）
hf download Qwen/Qwen3.8-27B --local-dir ./models/Qwen3.8-27B

# 2) 导出（默认参数）
tensorrt-edgellm-export ./models/Qwen3.8-27B ./onnx_out

# 3) 构建 LLM 引擎
./build/examples/llm/llm_build \
  --onnxDir=./onnx_out/llm \
  --engineDir=./engines/qwen3.8 \
  --maxBatchSize=1 --maxInputLen=2048 --maxKVCacheCapacity=8192

# 4) 构建视觉编码器（VLM）
./build/examples/multimodal/visual_build \
  --onnxDir=./onnx_out/visual --engineDir=./visual_engines/qwen3.8 \
  --minImageTokens=128 --maxImageTokens=512 --maxImageTokensPerImage=512

# 5) 推理
./build/examples/llm/llm_inference \
  --engineDir=./engines/qwen3.8 --visualEngineDir=./visual_engines/qwen3.8 \
  --maxBatchSize=1 --maxInputLen=2048 --maxKVCacheCapacity=8192
```

**显存预估**（BF16 27B）：
- 权重：~54 GB（FP16）→ 建议用 FP8/NVFP4 预量化版（若 HF 提供）或自量化
- KV cache：64 层 × 4 KV heads × 256 dim × 2 bytes × 2 (K+V) ≈ **262KB/token**（8K 上下文 ≈ 2.1 GB）

---

## 5. 常见问题

| 问题 | 处理 |
|---|---|
| 27B dense 显存大 | 用 `tensorrt-edgellm-quantize --quantize nvfp4/fp8` 自量化，或等 NVIDIA 预量化版 |
| 262K 超长上下文 | 按实际需求配 `maxInputLen`/`maxKVCacheCapacity`，避免 KV 爆炸 |
| 纯文本部署 | 若 `language_model_only=True` 变体则跳过 visual_build |
| GGUF | 不支持；只用 HF safetensors |
