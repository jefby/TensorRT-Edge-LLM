# Qwen3.6-35B-A3B 部署指南

> **模型**: Qwen3.6-35B-A3B（35B 总参数 / 3B 激活的稀疏 MoE，多模态 VLM）
> **支持状态**: ✅ 官方支持（CHANGELOG、supported-models 支持矩阵、性能基准均有收录）
> **参考**: TensorRT Edge-LLM v0.10.0

---

## 1. 支持概况（官方确认）

| 来源 | 内容 |
|---|---|
| **CHANGELOG** | 「Added Qwen3.5/Qwen3.6 MoE INT4 and NVFP4 frontend support, including XQA head-dim 256 / KV-ratio 8 handling」 |
| **支持矩阵** | `nvidia/Qwen3.6-35B-A3B-NVFP4`（预量化）、`Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` |
| **性能基准** | Jetson AGX Thor、DGX Spark（GB10）均有 LLM / VLM 两种模式数据 |
| **测试配置** | `tests/defs/config.py` 收录，含 DFlash 推测解码变体 |
| **模型类型分发** | `config.json` 的 `model_type` 为 `qwen3_5_moe` 时走 `Qwen3_5MoeCausalLM`；未注册类型回退默认 `CausalLM` |

**关键架构特性**（已处理）：
- 稀疏 MoE（35B 总 / 3B 激活）— NVFP4 MoE 插件 / INT4 MoE 插件
- XQA head-dim 256、KV-ratio 8 — XQA 解码内核已适配
- 多模态（含视觉编码器）— VLM 流水线

---

## 2. 推荐流程（方案 A：直接下载预量化检查点）

> NVIDIA 已发布 NVFP4 预量化检查点，**跳过自量化步骤**，最快路径：

```bash
# 1) 下载权重（NVFP4 预量化版，已含 hf_quant_config.json）
pip install huggingface_hub && hf auth login   # 如为 gated 模型需登录
hf download nvidia/Qwen3.6-35B-A3B-NVFP4 --local-dir ./models/Qwen3.6-35B-A3B-NVFP4

# 2) 验证本地目录内容
ls ./models/Qwen3.6-35B-A3B-NVFP4/
# 应包含: config.json, hf_quant_config.json, *.safetensors, tokenizer.json, ...

# 3) ONNX 导出（多模态模型会自动导出 LLM + 视觉编码器）
tensorrt-edgellm-export ./models/Qwen3.6-35B-A3B-NVFP4 ./onnx_out

# 4) 构建 LLM 引擎（Jetson Thor / 数据中心 GPU 上执行）
export LD_LIBRARY_PATH=$TRT_PACKAGE_DIR/lib:$LD_LIBRARY_PATH
./build/examples/llm/llm_build \
  --onnxDir=./onnx_out/llm \
  --engineDir=./engines/Qwen3.6-35B-A3B \
  --maxBatchSize=1 \
  --maxInputLen=2048 \
  --maxKVCacheCapacity=4096

# 5) 构建视觉编码器引擎（VLM 必需）
./build/examples/multimodal/visual_build \
  --onnxDir=./onnx_out/visual \
  --engineDir=./visual_engines/Qwen3.6-35B-A3B \
  --minImageTokens=128 --maxImageTokens=512 --maxImageTokensPerImage=512

# 6) 推理
./build/examples/llm/llm_inference \
  --engineDir=./engines/Qwen3.6-35B-A3B \
  --visualEngineDir=./visual_engines/Qwen3.6-35B-A3B \
  --maxBatchSize=1 --maxInputLen=2048 --maxKVCacheCapacity=4096
```

---

## 3. 备选流程（方案 B：BF16 原版自量化）

如需 FP8 / INT4-AWQ / 自定义量化精度：

```bash
# 1) 下载 BF16 原版
hf download Qwen/Qwen3.5-35B-A3B --local-dir ./models/Qwen3.5-35B-A3B
# （注意：Qwen3.6-35B-A3B 若无 BF16 公开版，可直接用上面的 NVFP4 版）

# 2) 自量化（可选：nvfp4 / fp8 / int4_awq）
tensorrt-edgellm-quantize ./models/Qwen3.5-35B-A3B ./models/Qwen3.5-35B-A3B-nvfp4 \
  --quantize nvfp4 \
  --calib-dataset cnn_dailymail

# 3) 之后同方案 A 的 3~6 步
```

---

## 4. 其他部署形态

| 形态 | 命令 | 说明 |
|---|---|---|
| **DFlash 推测解码** | 导出/构建时用 `--specBase` / `--specDraft` | 测试配置已有 `Qwen3.6-35B-A3B-DFlash` 变体 |
| **MTP 推测解码** | `AutoModel.from_pretrained(mtp_base=True)` | Qwen3.5-MoE MTP 路径 |
| **INT4 GPTQ** | 直接下载 `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4` | INT4 MoE 插件路径 |
| **多设备 TP**（v0.10.0） | 运行时传 `parallelConfig` | NCCL 张量并行，单机多 GPU 分载 35B |

---

## 5. 常见问题

| 问题 | 处理 |
|---|---|
| **显存不足** | 用 NVFP4 预量化版（约 18GB）；或减 `maxInputLen`/`maxKVCacheCapacity`/`maxBatchSize`；或启用多设备 TP |
| **导出报「unknown model_type」** | 确认 `model_type` 字段；`qwen3_5_moe` 已注册，其他回退 `CausalLM` |
| **视觉编码器缺失** | 纯文本 LLM 版检查点无 `visual/` 输出，跳过 visual_build，`--visualEngineDir` 传空 |
| **精度不符** | NVFP4 需 `--dtype float16` 导出 + 检查 `hf_quant_config.json` 中 KV cache 量化设置 |
| **GGUF 权重** | 不支持；请用 HF safetensors（NVFP4 预量化或 BF16+自量化） |

---

## 6. 参考

- 支持矩阵: `docs/source/user_guide/getting_started/supported-models.md`
- 性能基准: `docs/source/user_guide/performance/performance-benchmarks.md`
- 量化指南: `docs/source/user_guide/features/quantization.md`
- 推测解码: `docs/source/user_guide/examples/speculative-decoding.md`
