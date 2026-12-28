# vgen-evaluation-harness

Protocol v1 视觉生成评测引擎（Python 包名 `vgen_eval`，CLI 入口 `vgen-eval` / `python -m vgen_eval`）。

当前 MVP 聚焦于 **文生图（T2I）组合指令遵循评测**：
- **主流 HTTP 服务后端**：`openai_image`（标准 OpenAI Images API 调用方 `POST {base_url}/images/generations`，兼容 vLLM-Omni、SGLang Diffusion 与商业网关；服务侧接入协议见 [docs/文生图服务接口协议.md](docs/文生图服务接口协议.md)）
- **默认本地模型后端**：`local_flux2_klein`（适配 `black-forest-labs/FLUX.2-klein-4B`，基于 `diffusers.Flux2KleinPipeline`）
- **内置离线自检后端**：`mock`（零模型下载、零 GPU 依赖）
- **评测任务**：`geneval`（6 类组合能力宏平均，支持官方 `geneval_subprocess` 子进程评分器与 `mock` 评分器）

---

## 安装与离线自检

推荐使用 Python 3.10+ 独立虚拟环境：

```bash
# 基础安装（含离线 mock 自检与测试依赖）
python -m venv .venv
.venv/bin/pip install -e ".[test]"

# 需要本地运行 FLUX.2-klein-4B 时再安装推理依赖
.venv/bin/pip install -e ".[local]"
```

执行离线测试与命令行自检：

```bash
# 单元测试与端到端 CLI 测试
.venv/bin/pytest -v

# 查看 Protocol v1 能力描述
.venv/bin/python -m vgen_eval describe

# 运行离线 mock 冒烟配置（使用 tests/data/smoke_geneval.jsonl）
.venv/bin/python -m vgen_eval run configs/smoke_mock.yaml
```

---

## 配置文件说明

仓库提供三份参考配置：
- `configs/smoke_mock.yaml`：离线自检配置（`model.backend: mock` + `scorer.backend: mock`）。
- `configs/flux2_klein_4b_geneval.yaml`：本地 GPU 评测配置（`FLUX.2-klein-4B` 默认参数：`1024x1024`、`num_inference_steps: 4`、`guidance_scale: 1.0`、`bfloat16`、`num_images_per_prompt: 4`、`warmup: 1`）。
- `configs/openai_image_geneval.yaml`：OpenAI Images API 兼容服务评测配置（`model.backend: openai_image`，调用 `POST {base_url}/images/generations`，默认透传 `seed` / `num_inference_steps` / `guidance_scale` 到 `extra_body`，对接严格商业网关时可设 `send_diffusion_params: false`）。

最小配置示例：

```yaml
run:
  name: flux2-klein-4b-geneval
  output_root: runs          # 与 output_dir 互斥；平台接入时使用 output_dir

model:
  name: black-forest-labs/FLUX.2-klein-4B
  backend: local_flux2_klein # local_flux2_klein | openai_image | mock
  device: cuda:0             # 可通过环境变量 VGEN_EVAL_DEVICE 覆盖
  dtype: bfloat16            # bfloat16 | float16 | float32
  cpu_offload: false
  height: 1024
  width: 1024
  num_inference_steps: 4
  guidance_scale: 1.0
  num_images_per_prompt: 4
  seed: 42

scorer:
  backend: geneval_subprocess
  # python_executable: /path/to/geneval-venv/bin/python
  geneval_repo: /path/to/geneval
  model_path: /path/to/geneval/object_detector
  timeout: 1800.0
  extra_args: []

runtime:
  concurrency: 1
  warmup: 1

tasks:
  - id: geneval
    name: geneval
    dataset_path: data/geneval/evaluation_metadata.jsonl
```

配置约束：
- 严格拒绝未知键（不允许直接写入 `api_key` 等明文密钥，密钥只能通过 `model.api_key_env` 声明环境变量名）。
- `height`、`width` 必须为 16 的正整数倍；配置显式 `seeds` 时其长度必须等于 `num_images_per_prompt`。
- 解析后的配置严格幂等，`config_sha256` 用于 `resume` 一致性校验。

---

## 运行产物结构

独立 CLI 使用 `run.output_root` 时生成 `<output_root>/<YYYYMMDDTHHMMSSZ>__<safe_name>[_N]/`；平台调用使用 `run.output_dir` 时直接扁平写入该目录（若已存在 `manifest.json` 或 `config.yaml` 则返回退出码 `2`）。

```text
<run_root>/
  config.yaml                       # 规范化后的 resolved 配置（不含密钥）
  manifest.json                     # 不可变身份、config_sha256、任务状态与 context
  summary.json                      # Suite 级汇总
  tasks/<task_id>/
    samples.jsonl                   # 数据集快照（resume 时逐条校验防漂移）
    responses.jsonl                 # 追加写入的逐图生成记录（含 SHA-256、耗时、显存、错误）
    predictions.jsonl               # 最终逐图评测记录（含 pred/gold/correct/score/error）
    summary.json                    # 任务总分、6 类子项、性能统计（perf）与 score_valid
    geneval_results.jsonl           # 使用 geneval_subprocess 时的原始评分器输出
    artifacts/
      00000/
        metadata.jsonl              # 官方 GenEval prompt 元数据
        samples/
          0000.png
          0001.png
          ...
```

---

## Protocol v1 契约摘要

- **CLI 子命令**：
  - `python -m vgen_eval describe`：向 stdout 输出单行 JSON 能力描述。
  - `python -m vgen_eval run <config.yaml> [--limit N]`：执行评测，`--limit N` 覆盖每个任务的 prompt 条数。
  - `python -m vgen_eval resume <run_dir>`：校验 `config_sha256`、`context`、`samples.jsonl` 与产物 SHA-256，复用已通过校验的图像并重跑失败/缺失样本；已完成且 `score_valid == true && num_errors == 0` 的任务直接跳过并发送 `task_skipped`。
- **流分流**：stdout 仅输出 JSONL 事件（`run_start`、`start`、`progress`、`item`、`stage`、`done`、`task_skipped`、`run_done`、`run_failed`）；stderr 输出 `run directory: ...`、进度条与错误诊断。
- **退出码**：
  - `0`：全部任务完成且 `score_valid == true`
  - `1`：运行时异常，或任务结束但存在 `score_valid == false`
  - `2`：参数错误、配置非法或 `output_dir` 已初始化（stdout 无事件）
- **两阶段显存隔离**：单个任务先完成全部待生成图像，显式调用 `backend.close()` 释放模型与显存后，再启动评分器 `scorer.score_task()`。

---

## 当前已验证范围与已知局限

- **已验证**：配置解析与严格校验、`RunStore` 与 Protocol v1 产物结构、GenEval 宏平均与错误口径、`GenEvalSubprocessScorer` 子进程协议（stub 验证）、两阶段生命周期与断点续跑、`Flux2KleinBackend` 离线单元测试、完整 CLI 子进程端到端测试。
- **尚未验证（已知局限）**：
  - 尚未在真实 GPU 上运行 `FLUX.2-klein-4B` 全量 553 prompt（2,212 图）与官方 Mask2Former GenEval 评分器进行实测对齐，因此产物与 `describe` 中固定标记 `official_alignment: "unverified"`。
  - 外部 OpenAI Images API 兼容文生图服务接入协议与 `curl` 自检见 [docs/文生图服务接口协议.md](docs/文生图服务接口协议.md)。
  - 完整 GenEval 协议说明与评分器隔离环境配置见 [docs/GenEval评测协议与环境准备.md](docs/GenEval评测协议与环境准备.md)。
  - Artificial Analysis Image Arena 评测方法、`FLUX.2-klein-4B` 官方资料核对与 `108` 服务器实测观测命令见 [docs/ImageArena与FLUX2-klein-4B评测说明.md](docs/ImageArena与FLUX2-klein-4B评测说明.md)。
