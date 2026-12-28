# GenEval 评测协议与环境准备

本文说明 `vgen-evaluation-harness` 对 GenEval 评测协议的实现口径、官方数据与评分器环境的准备步骤，以及 `FLUX.2-klein-4B` 与 `FLUX.2-klein-base-4B` 的参数区分。

---

## 1. GenEval 六类任务与宏平均规则

官方 [GenEval](https://github.com/djghosh13/geneval) 评测集包含 **553 条英文 prompt**，按官方默认协议每条生成 **4 张图**（共 2,212 张），覆盖 6 类组合生成子任务（`tag`）：

1. `single_object`（单物体）
2. `two_object`（双物体）
3. `counting`（计数）
4. `colors`（单物体颜色）
5. `position`（空间位置关系）
6. `color_attr`（多物体颜色属性绑定）

### 聚合口径

- **子任务准确率**：该 `tag` 下满足所有约束的图像数 / 该 `tag` 下成功评测图像数（单位为 `fraction`，范围 `[0, 1]`，方向 `higher`）。
- **总体分数（`overall`）**：对当前数据集中出现的 `tag` 子任务准确率取**等权算术平均（宏平均）**，而不是对全部样本混合求均值（pooled mean），也不是“每条 prompt 至少一张成功”的比例。
- **子集覆盖标记**：若使用 `--limit` 或自定义子集导致 6 类标签未全部出现，`summary.json` 会明确记录 `present_tags`、`missing_tags` 和 `all_six_tags_present: false`。
- **失败样本与 `score_valid`**：
  - 生成失败或评分器缺失/报错的样本均保留在 `predictions.jsonl` 中，记 `correct: null`、`score: null` 并保留 `generation_error` / `scoring_error`，不静默剔除样本。
  - 只要存在任意一条错误样本（`num_errors > 0`），`score_valid` 强制为 `false`，CLI 退出码为 `1`。

---

## 2. 官方数据获取与目录组织

官方 prompt 元数据文件为 `djghosh13/geneval` 仓库中的 `prompts/evaluation_metadata.jsonl`。

```bash
mkdir -p data/geneval
git clone https://github.com/djghosh13/geneval /path/to/geneval
cp /path/to/geneval/prompts/evaluation_metadata.jsonl data/geneval/evaluation_metadata.jsonl
```

在配置文件中，`tasks[].dataset_path` 既可以直接指向 `evaluation_metadata.jsonl` 文件，也可以指向包含该文件的目录（例如 `data/geneval`）。

运行期间，引擎会在 `tasks/<task_id>/artifacts/` 下自动生成与官方 `evaluate_images.py` 兼容的目录结构：

```text
tasks/geneval/artifacts/
  00000/
    metadata.jsonl          # 对应 prompt 原始元数据行
    samples/
      0000.png
      0001.png
      0002.png
      0003.png
  00001/
    ...
```

---

## 3. GenEval 独立评分器虚拟环境（Mask2Former）

官方 `evaluate_images.py` 依赖较旧版本的 `mmdet` / `mmcv` / `open-clip-torch` 等包，容易与现代 `diffusers`（`FLUX.2-klein` 所需环境）产生依赖冲突。因此**强烈建议为 GenEval 评分器创建独立虚拟环境**，通过配置项 `scorer.python_executable` 隔离调用：

1. 在独立虚拟环境（如 `/path/to/geneval-venv`）中按 [djghosh13/geneval](https://github.com/djghosh13/geneval) 官方说明安装 `mmdet`、`mmcv`、`open-clip-torch`、`clip-benchmark` 等依赖。
2. 下载官方 Mask2Former 目标检测器权重到指定目录（例如 `/path/to/geneval/object_detector`）：
   ```bash
   cd /path/to/geneval
   bash evaluation/download_models.sh /path/to/geneval/object_detector
   ```
3. 在评测 YAML 中指定解释器、仓库路径与权重路径：
   ```yaml
   scorer:
     backend: geneval_subprocess
     python_executable: /path/to/geneval-venv/bin/python
     geneval_repo: /path/to/geneval
     model_path: /path/to/geneval/object_detector
     device: cuda
     timeout: 1800.0
     extra_args: []
   ```

> **Blackwell（`sm_120`）GPU 说明**：`mmcv-full==1.7.2` 缺少 `sm_120` 架构预编译 wheel/CUDA kernel（如 RTX 6000D / RTX 5090）。在这类 GPU 上可将 `scorer.device` 设为 `cpu`：评分器会以 `CUDA_VISIBLE_DEVICES=""` 通过内置轻薄 shim 运行上游 `evaluate_images.py`（仅在内存中放宽 `assert DEVICE == "cuda"`，无需改动上游 `geneval` 仓库），生成阶段仍正常使用 GPU。
>
> **高核数 CPU 多进程分片加速**：当 `scorer.device: cpu` 时，可在 YAML 中设置 `scorer.num_workers`（如 `16`），或在执行/续跑（`resume`）时通过环境变量 `VGEN_EVAL_SCORER_WORKERS=16` 临时开启多进程分片（通过环境变量覆盖不会改变 `config.yaml` / `config_sha256` 及任务上下文，兼容既有续跑目录）。评分器会按 prompt 目录轮询分片并以符号链接组织临时分片目录（零图像拷贝），自动限制各子进程的 OpenMP/BLAS 线程数（也可通过 `VGEN_EVAL_SCORER_THREADS` 显式指定），最后按确定性顺序合并写入 `geneval_results.jsonl`。

引擎会在生成阶段结束后先调用 `backend.close()` 卸载生成模型并清理 CUDA 缓存，再以子进程启动 `evaluate_images.py`，避免生成模型与检测器争抢显存。

---

## 4. FLUX.2-klein-4B 与 FLUX.2-klein-base-4B 参数区别

`FLUX.2-klein` 系列包含步数蒸馏版本与非蒸馏基础版本，推理超参不可混用：

| 模型 | 类型 | `num_inference_steps` | `guidance_scale` | `dtype` | 默认分辨率 |
| --- | --- | --- | --- | --- | --- |
| `black-forest-labs/FLUX.2-klein-4B` | 步数蒸馏版（默认配置） | `4` | `1.0` | `bfloat16` | `1024x1024` |
| `black-forest-labs/FLUX.2-klein-base-4B` | 非蒸馏基础版 | `50` | `4.0` | `bfloat16` | `1024x1024` |

其他说明：
- 默认 `seed: 42` 配合 `num_images_per_prompt: 4` 时，每条 prompt 依次使用种子 `42, 43, 44, 45`；也可通过 `seeds: [...]` 显式指定长度为 `num_images_per_prompt` 的种子列表。
- 建议正式测速时将 `runtime.warmup` 设为 `1`，以便将首次冷启动耗时单独记录在 `perf.cold_start_seconds` 中，避免污染稳态延迟统计。
- 显存紧张时可设置 `model.cpu_offload: true`（此时随机数生成器自动切至 CPU 设备），也可通过环境变量 `VGEN_EVAL_DEVICE` 在不改 YAML 的前提下切换目标 GPU。
- 若被测模型以 HTTP 服务形式部署（如 vLLM-Omni、SGLang Diffusion 或兼容 OpenAI Images API 的网关），可将 `model.backend` 设为 `openai_image` 并参考 [configs/openai_image_geneval.yaml](../configs/openai_image_geneval.yaml) 与 [docs/文生图服务接口协议.md](文生图服务接口协议.md) 配置 `base_url`、`api_key_env`、`response_format` 与 `send_diffusion_params`。

---

## 5. 官方对齐状态说明

当前版本的 `describe`、`summary.json` 与任务 `summary.json` 均固定输出：

```json
"official_alignment": "unverified"
```

在完成以下真实 GPU 验证并核对结果之前，不得将该字段改为已验证状态：
1. 在 GPU 上使用 `black-forest-labs/FLUX.2-klein-4B` 跑通官方 553 条 prompt × 4 图（共 2,212 图）。
2. 使用真实 Mask2Former 权重运行 `geneval_subprocess` 评分，并与官方 `evaluation/summary_scores.py` 计算出的 6 类子项和 `overall` 逐项对齐。
