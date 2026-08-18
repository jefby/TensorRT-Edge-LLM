# nvidia/Qwen3.6-35B-A3B-NVFP4 仓库分析

> **分析日期**: 2026-07-30
> **来源**: [HuggingFace 仓库](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4/tree/main)
> **下载总量**: 21.85 GB（3 个 safetensors 分片）

---

## 1. 仓库概况

| 项 | 值 |
|---|---|
| **基础模型** | `Qwen/Qwen3.6-35B-A3B`（阿里 Qwen，第三方模型） |
| **许可证** | Apache-2.0（商用/非商用均可） |
| **量化工具** | NVIDIA Model Optimizer（modelopt 0.44.0） |
| **参数量** | 35B 总 / **3B 激活**（稀疏 MoE + Hybrid Attention） |
| **输入模态** | Text + Image + Video（多模态 VLM） |
| **上下文长度** | 最大 262K tokens |
| **下载量** | 1230 万+ 次，点赞 557 |
| **发布日期** | 2026-05-28 |
| **官方声明支持** | vLLM 运行时；Hopper / Blackwell 硬件 |

---

## 2. 文件清单与大小

```
model-00001-of-00003.safetensors   9,543 MB   ┐
model-00002-of-00003.safetensors   9,540 MB   ├─ 3 分片 = 21.85 GB（十进制）
model-00003-of-00003.safetensors   3,256 MB   ┘  = 23.4 GB（二进制）
model.safetensors.index.json        13 MB      ← 权重索引
config.json                         0.1 MB     ← 架构配置
hf_quant_config.json                ~35 KB     ← ★ 量化元数据（部署关键）
tokenizer.json                      12 MB
vocab.json                          6.4 MB
chat_template.jinja                           ← 聊天模板
generation_config.json                       ← 生成参数
preprocessor_config.json                     ← 视觉预处理
video_preprocessor_config.json               ← 视频预处理
configuration.json                           ← ModelOpt 配置
.quant_summary.txt                 4.5 MB     ← 量化统计报告
```

---

## 3. 架构（config.json）

| 字段 | 值 | 说明 |
|---|---|---|
| `model_type` | `qwen3_5_moe` / `qwen3_5_moe_text` | ✅ 已注册（`Qwen3_5MoeCausalLM`） |
| `architectures` | `Qwen3_5MoeForConditionalGeneration` | 多模态条件生成 |
| `hidden_size` | 2048 | |
| `num_hidden_layers` | 40 | |
| `num_attention_heads` | 16（KV heads: **2**） | GQA |
| `head_dim` | **256** | ✅ XQA head-dim 256 已适配 |
| `num_experts_per_tok` | 8 | top-8 路由 |
| `moe_intermediate_size` | 512 | 每专家小 FFN |
| `vocab_size` | 248,320 | |
| `tie_word_embeddings` | False | |
| `vision_config` | hidden 1152, depth 27 | ✅ 视觉编码器（VLM） |
| 层类型 | Hybrid：`linear_attn`（GDN）+ `self_attn` + MoE MLP | Qwen3.5 混合架构 |

---

## 4. 量化方案（hf_quant_config.json）⚠️ 重点

| 项 | 值 |
|---|---|
| `quant_algo` | **MIXED_PRECISION**（混合精度，非纯 NVFP4） |
| `kv_cache_quant_algo` | **FP8**（KV cache 自动 FP8） |
| `exclude_modules` | `mtp.*`（MTP 预测头层不量化） |
| 量化层数 | 291 层 |

**逐层精度分布**：

| 层类型 | 量化算法 | 说明 |
|---|---|---|
| MoE `experts`（专家 FFN） | **W4A16_NVFP4**（group_size 16） | 权重 4-bit + FP8 scale，激活 16-bit |
| MoE `shared_expert` | **W4A16_NVFP4**（group_size 16） | 同上 |
| `linear_attn`（GDN 投影 qkv/z/out） | **FP8** | 线性注意力投影 |
| `self_attn`（q/k/v/o_proj） | FP8 | 注意力投影 |
| KV cache | **FP8** | 自动启用 FP8 KV |

> ⚠️ 对应项目 `config.py` 的 `QUANT_NVFP4_A16 = "nvfp4_a16"`（W4A16），由 v0.10.0 新增的 `cpp/plugins/nvfp4A16MoePlugin/` 执行，而非 W4A4 纯 NVFP4 路径。

---

## 5. 与 TensorRT Edge-LLM 的适配性

| 特性 | 状态 |
|---|---|
| `model_type=qwen3_5_moe_text` | ✅ 已注册（`Qwen3_5MoeCausalLM`） |
| NVFP4-A16 混合精度 | ✅ `nvfp4_a16` + v0.10.0 `nvfp4A16MoePlugin` |
| FP8 KV cache | ✅ 元数据自动启用，无需额外参数 |
| GDN linear_attn | ✅ Qwen3.5 hybrid 支持（`LAYER_GDN`） |
| head_dim 256 XQA | ✅ CHANGELOG 明确适配 |
| MTP exclude | ✅ 导出器保留 MTP 层（可做 MTP 推测解码） |
| 视觉编码器 | ✅ VLM 流水线自动导出 |
| FP8 权重层 | ✅ FP8 线性路径 |

---

## 6. 部署命令

```bash
# 1) 下载（~22 GB）
hf download nvidia/Qwen3.6-35B-A3B-NVFP4 --local-dir ./models/Qwen3.6-35B-A3B-NVFP4

# 2) 导出（默认参数即可，量化元数据自动读取）
tensorrt-edgellm-export ./models/Qwen3.6-35B-A3B-NVFP4 ./onnx_out

# 3) 构建
llm_build --onnxDir=./onnx_out/llm --engineDir=./engines/qwen3.6 \
  --maxBatchSize=1 --maxInputLen=2048 --maxKVCacheCapacity=4096
visual_build --onnxDir=./onnx_out/visual --engineDir=./visual_engines/qwen3.6 \
  --minImageTokens=128 --maxImageTokens=512 --maxImageTokensPerImage=512

# 4) 推理
llm_inference --engineDir=./engines/qwen3.6 --visualEngineDir=./visual_engines/qwen3.6 ...
```

**注意**：① 带 `mtp.*` 层（可做 MTP 推测解码）；② 40 层 hybrid（GDN + attention）需 `HybridCacheManager`（项目内置）。
