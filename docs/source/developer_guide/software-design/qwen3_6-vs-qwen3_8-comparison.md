# Qwen3.6-35B-A3B vs Qwen3.8-27B 对比

> **记录日期**: 2026-07-30
> **数据来源**: HuggingFace 仓库实测（config.json + 文件大小）

---

## 1. 核心参数对比

| 维度 | **Qwen3.6-35B-A3B** | **Qwen3.8-27B** |
|---|---|---|
| **架构** | 🧩 稀疏 MoE（35B 总 / **3B 激活**） | 📦 Dense 稠密（27B 全激活） |
| `model_type` | `qwen3_5_moe` / `qwen3_5_moe_text` | `qwen3_5` / `qwen3_5_text` |
| **层数** | 40 | **64** |
| `hidden_size` | 2048 | **5120** |
| 注意力头 | 16（KV: **2**） | 24（KV: **4**） |
| `head_dim` | 256 | 256 |
| FFN | MoE：8 experts/tok，expert 512 | Dense：intermediate 17408 |
| **激活参数/token** | **~3B**（仅 8 个专家） | **~27B**（全部） |
| 上下文 | 262K | 262K |
| vocab | 248,320 | 248,320 |
| 模态 | Text + Image + Video | Text + Image + Video |
| 每层结构 | GDN linear_attn + self_attn + MoE | dense attention + FFN |

## 2. 文件与显存

| 维度 | **Qwen3.6-35B-A3B-NVFP4** | **Qwen3.8-27B** |
|---|---|---|
| HF 权重 | **21.85 GB**（3 分片，⚠️ 已预量化） | **51.77 GB**（18 分片，BF16 原版） |
| 预量化版 | ✅ NVFP4 官方发布（nvidia 仓库） | ❌ 暂无（需自量化） |
| FP16 理论权重 | ~70 GB | ~54 GB |
| NVFP4/FP8 量化后 | ~22 GB | ~30 GB |
| 部署显存门槛 | **低**（~24GB 卡可跑） | 高（BF16 需 54GB+，量化后 ~30GB） |

## 3. 性能特性（关键差异）

| 维度 | Qwen3.6-35B-A3B | Qwen3.8-27B |
|---|---|---|
| **推理速度** | ⚡ 快约 9 倍（3B 激活 vs 27B 全算） | 慢（每 token 计算量大） |
| **显存占用** | 低（但需加载全部 35B 权重） | 高 |
| **模型能力/质量** | 受限于 3B 激活（每专家小） | 💪 更强（27B 全部参数参与计算） |
| **适合场景** | 高并发、低延迟、边缘部署 | 高质量单流、离线批量 |

> 类比：MoE(3B激活) ≈ "27B 的知识容量，3B 的算力"；Dense 27B ≈ "27B 知识 + 27B 算力"。前者快但每 token 推理质量略逊，后者慢但更强。

## 4. TensorRT Edge-LLM 适配

| 维度 | Qwen3.6-35B-A3B | Qwen3.8-27B |
|---|---|---|
| 支持状态 | ✅ 官方（预量化版直接可用） | ✅ Day-0 支持 |
| 量化路径 | `nvfp4_a16`（NVFP4-A16 MoE 插件） | 自量化 FP8/NVFP4（标准 dense 路径） |
| 特殊内核 | NVFP4-A16 MoE 插件、GDN hybrid、XQA-256 | XQA-256、标准 FMHA |
| 部署复杂度 | 中（MoE + hybrid + 多模态） | 低（纯 dense + 多模态） |
| 推测解码 | MTP / DFlash 均可 | 标准 vanilla（或 EAGLE） |

## 5. 选型建议

| 你的需求 | 选谁 |
|---|---|
| 边缘设备（Jetson Thor）、高并发、低延迟 | ⭐ Qwen3.6-35B-A3B-NVFP4（22GB 预量化 + 3B 激活极快） |
| 单卡 24GB 部署 | Qwen3.6-35B-A3B-NVFP4（唯一可行） |
| 追求生成质量、长文本推理 | ⭐ Qwen3.8-27B（27B dense 更强，需 54GB 或量化） |
| 数据中心 A100/H100，不差显存 | Qwen3.8-27B（FP8 后 ~30GB，质量优先） |
| 最快拿到手部署 | Qwen3.6-35B-A3B-NVFP4（免量化直接导出） |

**一句话**：Qwen3.6-35B-A3B = 又快又省显存但能力折中；Qwen3.8-27B = 能力更强但更慢更吃显存。两者都是多模态、262K 上下文、Apache-2.0，且均被项目完整支持。
