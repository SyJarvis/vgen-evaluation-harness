# Artificial Analysis Image Arena 与 FLUX.2-klein-4B 评测说明

本文记录 Artificial Analysis Image Arena（Quality Elo vs Latency）的评测方法、与本仓库 GenEval 评测的互补关系、`FLUX.2-klein-4B` 官方资料核对情况，以及 `108` 服务器上的实测数据与常用观测核验命令。

---

## 1. Artificial Analysis Image Arena（Quality Elo vs Latency）评测方法

Artificial Analysis Image Arena 通过二维散点图呈现文生图模型在 **主观偏好质量（Quality Elo）** 与 **生成延迟（Latency）** 上的综合表现。理解该图表时需分别明确纵轴统计模型与横轴测速口径。

### 1.1 纵轴：Quality Elo

- **匿名成对盲测（Blind Pairwise A/B）**：
  - 对同一条 prompt 并行展示两个匿名模型的生成结果，并随机化左右顺序以降低位置偏置。
  - 由经过质控筛选的评审团进行成对投票；平台过滤低质量会话并定期刷新 prompt 集，防止过拟合或刷榜。
  - 题目覆盖文字渲染、人体结构、复杂排版、光影材质、设计/广告等多类场景与能力维度。
- **Bradley-Terry 全局最大似然拟合**：
  - 使用 Bradley-Terry 模型对全部历史成对胜负记录进行联合最大似然估计，避免传统逐局增量 Elo 更新带来的对局顺序偏差。
  - 胜率建模公式：
    ```text
    P(A wins B) = 1 / (1 + 10^((R_B - R_A) / 400))
    ```
  - 以固定参考模型作为 `1000` 分锚点保持跨时间纵向可比性，同时提供 **95% 置信区间**；当两个模型的置信区间存在重叠时，不应宣称其中一方显著领先。

### 1.2 横轴：Latency（两种口径区分）

讨论生成速度时必须区分以下两种统计口径，二者不可直接横向混比：

| 口径 | 测量对象与方式 | 包含范围 | 典型代表 |
| --- | --- | --- | --- |
| Artificial Analysis 平台统一口径 | 定时（如每 2 小时）探测公开 Serverless API，统计提交请求到完整收到图像文件的端到端耗时，并取 **3 天中位数**以过滤网络与排队抖动 | 含网络传输、网关调度、云端排队与模型推理 | Image Arena 横轴公开榜单数据 |
| 模型厂商自测口径 | 在固定本地 GPU、分辨率、步数与数值精度（BF16 / FP8 / NVFP4）下测得的预热后稳态推理耗时 | 仅模型本地推理，不含公网传输与云端排队 | BFL 博客所述“亚秒级”本地推理延迟 |

### 1.3 Pareto 前沿与 GenEval 的互补关系

- **Pareto 前沿解读**：在 `Quality Elo（越高越好） vs Latency（越低越好）` 二维图中，位于左上角边界的模型构成 Pareto 最优前沿——在该边界上不存在“既更快又更高 Elo”的其他模型。
- **与 GenEval 的互补关系**：对照 [图像生成模型基准测试](../wiki/图像生成模型基准测试.md) 中的四层质量评估框架：
  - **Image Arena** 衡量 **第 2 层（感知质量与人类整体偏好）**，反映审美、构图、材质、文字观感与综合使用偏好。
  - **GenEval** 衡量 **第 1 层（任务正确性）**，通过目标检测与属性判别精确检验主体、数量、颜色、空间位置与属性绑定是否满足约束（协议细节见 [GenEval 评测协议与环境准备](GenEval评测协议与环境准备.md)）。
  - 两类指标处于不同评估层次，互为补充、不可相互替代：高 Elo 不保证计数或空间位置严格准确，高 GenEval 也不等同于更优视觉审美。

---

## 2. `FLUX.2-klein-4B` 官方资料核对与参考区间

### 2.1 已核对的官方 Model Card 与博客信息

已核对本地缓存的官方 Model Card（`108:/mnt/data3/runke.zhong/workspace/models/FLUX.2-klein-4B/README.md`）以及 BFL 官方发布博客（[bfl.ai/blog/flux2-klein-towards-interactive-visual-intelligence](https://bfl.ai/blog/flux2-klein-towards-interactive-visual-intelligence)）：

- **公开指标范围**：BFL 官方 Model Card 与博客 **未公布 GenEval 或 DPG-Bench 的官方分数表格**；官方重点展示 Quality Elo vs Latency 权衡、约 13GB VRAM 的硬件定位以及安全评估说明。
- **官方 `Diffusers` 推荐推理参数**：
  - Pipeline：`Flux2KleinPipeline`
  - 精度：`bfloat16`
  - 分辨率：`1024x1024`
  - 步数与引导：`num_inference_steps=4`、`guidance_scale=1.0`（模型配置 `is_distilled: true`）

### 2.2 第三方 / 社区公开复测参考区间（非 BFL 官方声明）

以下数值来源于第三方与社区公开复测汇总，**不属于 BFL 官方声明指标**，仅用于全量实测产出后的量级合理性核对：

| 基准 | 第三方 / 社区参考区间 | 口径波动说明 |
| --- | --- | --- |
| GenEval | 约 `0.78–0.83`（常见全精度复测集中在 `~0.81–0.83`） | 受 distilled vs base 版本、随机种子、是否启用 prompt 改写等设置影响 |
| DPG-Bench | 约 `85.3–85.5` | 受评测脚本版本、单图裁切与 VQA 评分器环境影响 |

> 上述区间不得作为 BFL 官方成绩对外引用；正式结论应以本仓库全量实测产物及上游评分脚本核验结果为准。

---

## 3. `108` 服务器实测与运行观测命令（2026-12-28）

### 3.1 冒烟实测结果（`--limit 6`，共 24 图）

- **运行目录**：`runs/20261227T181112Z__flux2-klein-4b-geneval-108`
- **硬件与配置**：`108` 服务器 GPU 0（RTX 6000D），`--limit 6`（6 prompts × 4 图 = 24 图）
- **覆盖率与有效性**：
  - 覆盖率：`24/24`（`num_errors=0`，`score_valid=true`）
  - 标签分布：前 6 条 prompt 均为 `single_object`，`all_six_tags_present=false`
- **分数一致性核验**：
  - 框架输出 `tasks/geneval/summary.json` 与上游 `third_party/geneval/evaluation/summary_scores.py` 计算结果完全一致：`single_object=1.0`，`overall=1.00000`。
- **实测性能**：
  - 模型加载：`1.76s`
  - Warmup 冷启动：`1.65s`
  - 稳态单图生成中位数：`1.242s`（区间 `[1.238s, 1.250s]`）
  - 去噪耗时中位数：`1.057s`（4 steps）
  - 峰值显存：`17,763 MiB` allocated / `20,078 MiB` reserved
  - 端到端总耗时：`1m 31s`

### 3.2 全量正式实测结果（553 prompts，共 2,212 图，已完成）

- **运行目录**：`108:/mnt/data3/runke.zhong/workspace/vgen-evaluation-harness/runs/20261228T010123Z__flux2-klein-4b-geneval-full`
- **硬件与配置**：`configs/flux2_klein_4b_geneval_108.yaml`（`1024×1024`、`bfloat16`、`num_inference_steps=4`、`guidance_scale=1.0`、`num_images_per_prompt=4`、`seed=42`、`warmup=1`，`108` 服务器 GPU 0 RTX 6000D）
- **完成度与有效性**：
  - 退出码 `0`，`score_valid: true`
  - `num_prompts: 553`，`num_samples: 2212`，`num_errors: 0`
  - `all_six_tags_present: true`，`generation_completion_rate: 1.0`，`scoring_coverage_rate: 1.0`
- **执行耗时与资源统计**：
  - **图像生成（1× RTX 6000D）**：总墙钟耗时 `57m 08s`；稳态单图生成中位数 `1.237s`（P95 `1.240s`），去噪耗时中位数 `1.055s`；峰值显存 `17,763 MiB` allocated / `20,078 MiB` reserved。
  - **官方 GenEval 评分（Mask2Former Swin-S + OpenCLIP `ViT-L-14`）**：`scorer.device=cpu`，通过 24 分片 CPU resume（`VGEN_EVAL_SCORER_WORKERS=24 VGEN_EVAL_SCORER_THREADS=8`）约 `10` 分钟完成，清理后无分片残留。
- **六类分项成绩与一致性核验**：
  - 框架输出 `tasks/geneval/summary.json` 与上游 `third_party/geneval/evaluation/summary_scores.py` 计算结果完全一致：

| 任务分项（Tag） | 通过图像数 / 总图像数 | 得分（小数） | 得分（百分比） |
| --- | --- | --- | --- |
| `single_object` | `319 / 320` | `0.996875` | `99.69%` |
| `two_object` | `370 / 396` | `0.934343` | `93.43%` |
| `counting` | `278 / 320` | `0.868750` | `86.88%` |
| `colors` | `329 / 376` | `0.875000` | `87.50%` |
| `position` | `272 / 400` | `0.680000` | `68.00%` |
| `color_attr` | `251 / 400` | `0.627500` | `62.75%` |
| **Overall（6 任务宏平均）** | — | **`0.83041`** | **`83.04%`** |

- **上游脚本附加参考统计**：`% correct images = 82.23%`（`1,819 / 2,212`），`% correct prompts = 92.95%`。

### 3.3 常用观测与核验命令

以下命令在 `108` 服务器的仓库根目录 `/mnt/data3/runke.zhong/workspace/vgen-evaluation-harness` 下执行。示例中的 `python` 对应项目虚拟环境解释器（主框架为 `.venv/bin/python`，GenEval 评分环境为 `.venv-geneval/bin/python`）。

**1. 查看运行日志（生成与最终分片评分事件流）**

```bash
# 生成阶段 Protocol v1 JSONL 事件流
tail -n 20 logs/full_geneval_20261228.stdout.jsonl

# 已完成的 24 分片评分阶段 Protocol v1 JSONL 事件流
tail -n 20 logs/resume_sharded_20261228.stdout.jsonl
```

**2. 查看最终任务汇总分数与性能统计**

```bash
RUN_DIR=runs/20261228T010123Z__flux2-klein-4b-geneval-full
cat "$RUN_DIR/tasks/geneval/summary.json"
```

**3. 使用上游 `summary_scores.py` 交叉核验六类分项与 `overall`**

```bash
RUN_DIR=runs/20261228T010123Z__flux2-klein-4b-geneval-full
python third_party/geneval/evaluation/summary_scores.py \
  "$RUN_DIR/tasks/geneval/geneval_results.jsonl"
```

**4. 抽查 `predictions.jsonl` 失败样本原因并定位 `artifacts/` 原图**

```bash
RUN_DIR=runs/20261228T010123Z__flux2-klein-4b-geneval-full

# 列出前 10 条未通过或报错的样本（含 tag、prompt、reason、error 与图像相对路径）
python -c '
import json, pathlib
p = pathlib.Path("runs/20261228T010123Z__flux2-klein-4b-geneval-full/tasks/geneval/predictions.jsonl")
failed = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
failed = [r for r in failed if r.get("correct") is not True]
print(f"non-passing rows: {len(failed)}")
for r in failed[:10]:
    print(r["id"], r["tag"], "| reason:", r.get("reason"), "| error:", r.get("error"), "| img:", r.get("artifact_path"))
'

# 查看具体 prompt 目录下的元数据与生成的 4 张原图
ls -la "$RUN_DIR/tasks/geneval/artifacts/00000/samples/"
cat "$RUN_DIR/tasks/geneval/artifacts/00000/metadata.jsonl"
```
