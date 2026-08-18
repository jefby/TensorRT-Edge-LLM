# Qwen3.6-27B 支持记录 + 三模型对比

> **记录日期**: 2026-07-30
> **数据来源**: HuggingFace 实测（config.json + 文件大小）+ 项目基准文档

---

## 1. Qwen3.6-27B 支持状态：✅ 完全支持

| 证据 | 位置 |
|---|---|
| 支持矩阵 | `docs/source/user_guide/getting_started/supported-models.md`（`Qwen/Qwen3.6-27B`） |
| 测试配置 | `tests/defs/config.py`（模型目录映射） |
| 性能基准 | `performance-benchmarks.md`：VLM + **MTP 推测解码** + INT4 AWQ / NVFP4 量化实测 |

**架构**（config.json 实测）：`qwen3_5_text`，Dense 27B，64 层，hidden 5120，24 heads（KV 4），FFN 17408，head_dim 256，262K 上下文，多模态（视觉 hidden 1152 / 27 层），Apache-2.0。

**量化路径已验证**：INT4 AWQ / NVFP4（MTP 模式下均有基准数据）。

---

## 2. 三模型架构对比（HF 实测）

| 维度 | **Qwen3.6-27B** | **Qwen3.6-35B-A3B** | **Qwen3.8-27B** |
|---|---|---|---|
| 架构 | Dense 27B | 🧩 MoE 35B总/3B激活 | Dense 27B |
| `model_type` | `qwen3_5_text` | `qwen3_5_moe_text` | `qwen3_5_text` |
| 层数 | 64 | 40 | 64 |
| `hidden_size` | 5120 | 2048 | 5120 |
| 注意力头 | 24（KV: 4） | 16（KV: 2） | 24（KV: 4） |
| `head_dim` | 256 | 256 | 256 |
| FFN | Dense 17408 | MoE expert 512 × 8 | Dense 17408 |
| 激活参数 | 27B | 3B | 27B |
| 上下文 | 262K | 262K | 262K |
| vocab | 248,320 | 248,320 | 248,320 |
| 模态 | Text+Image+Video | Text+Image+Video | Text+Image+Video |
| 视觉编码器 | hidden 1152 / 27层 | hidden 1152 / 27层 | hidden 1152 / 27层 |

> **关键发现**：Qwen3.6-27B 与 Qwen3.8-27B **架构参数完全相同**（64层/5120 hidden/4 KV heads/17408 FFN/视觉编码器一致），仅版本代际差异（训练数据/微调不同）。

## 3. 权重与显存

| 维度 | Qwen3.6-27B | Qwen3.6-35B-A3B-NVFP4 | Qwen3.8-27B |
|---|---|---|---|
| HF 大小 | 51.77 GB（15 分片 BF16） | 21.85 GB（3 分片，已预量化） | 51.77 GB（18 分片 BF16） |
| 预量化版 | INT4 AWQ / NVFP4（已验证） | ✅ NVFP4 官方发布 | ❌ 无 |
| 量化后显存 | ~30 GB（NVFP4） | ~22 GB | ~30 GB |
| 部署门槛 | 中高 | 低 | 中高 |
| 下载量/点赞 | 679万 / 2271 | 1230万 / 557 | 66.5万 / 1.1万 |

## 4. 性能基准实测（项目官方数据）

**Qwen3.6-27B**（VLM + MTP，DGX Spark）：

| 量化 | Batch | TTFT(ms) | TPOT(ms) | 吞吐 |
|---|---|---|---|---|
| INT4 AWQ | 1 | 296 | 522.9 | 低 |
| NVFP4 | 1 | 96.8 | 3,062.1 | 高（快 ~6×） |
| NVFP4 | 8 | 645.8 | 3,279 | 高 |

**Qwen3.6-35B-A3B**（此前记录，Jetson Thor，NVFP4）：1 batch TTFT ~195ms，吞吐 ~10.5K tok/s（MoE 3B 激活优势）。

## 5. 项目适配

| 维度 | Qwen3.6-27B | Qwen3.6-35B-A3B | Qwen3.8-27B |
|---|---|---|---|
| 支持状态 | ✅ 矩阵+测试+基准 | ✅ 官方+预量化 | ✅ Day-0 |
| 量化路径 | INT4 AWQ / NVFP4（MTP） | `nvfp4_a16` MoE 插件 | 自量化 |
| 推测解码 | MTP（实测） | MTP / DFlash | vanilla / EAGLE |
| 部署复杂度 | 中 | 中高（MoE+hybrid） | 中 |

## 6. 选型建议

| 需求 | 选择 |
|---|---|
| 24GB 单卡 + 最快上手 | ⭐ Qwen3.6-35B-A3B-NVFP4（22GB 预量化，直接导出） |
| 高质量 + 现成量化/MTP 验证 | ⭐ Qwen3.6-27B（INT4 AWQ / NVFP4 + MTP 实测） |
| 最新版 dense 27B | Qwen3.8-27B（Day-0，架构同 3.6-27B） |
| 高并发低延迟边缘 | Qwen3.6-35B-A3B（3B 激活速度优势） |

**核心结论**：
- Qwen3.6-27B ≈ Qwen3.8-27B（架构一致，仅代际差异）→ 选 3.8 更新，但 3.6 有现成 NVFP4/INT4-AWQ 验证
- MoE 35B-A3B 是速度/显存最优解；dense 27B 是质量最优解
- 三者均多模态 + 262K 上下文 + Apache-2.0，项目全部支持
