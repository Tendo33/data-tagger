<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg">
  <img alt="data-tagger" src="docs/assets/hero-light.svg" width="100%">
</picture>

<br/>

<p><strong>面向 SFT 语料的多任务批量数据标注与格式化工具，支持本地 vLLM 推理与 OpenAI 兼容远程 API。</strong></p>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-v0.1.0-3B82F6?style=flat-square&labelColor=18181B" alt="Version v0.1.0" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-27272A?style=flat-square&labelColor=18181B&logo=python&logoColor=E4E4E7" alt="Python 3.11+" /></a>
  <a href="datatagger/tagger/"><img src="https://img.shields.io/badge/inference-vLLM%20%C2%B7%20API-27272A?style=flat-square&labelColor=18181B" alt="vLLM and OpenAI-compatible API" /></a>
  <a href="datatagger/utils/"><img src="https://img.shields.io/badge/vectors-Faiss%20%C2%B7%20Milvus-27272A?style=flat-square&labelColor=18181B" alt="Faiss and Milvus" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-3F3F46?style=flat-square&labelColor=18181B" alt="MIT License" /></a>
</p>

<p>
  <a href="#快速开始">快速开始</a> &nbsp;&middot;&nbsp;
  <a href="#核心能力">核心能力</a> &nbsp;&middot;&nbsp;
  <a href="#支持的标注任务">标注任务</a> &nbsp;&middot;&nbsp;
  <a href="#架构与数据流">架构</a> &nbsp;&middot;&nbsp;
  <a href="#详细参考">详细参考</a>
</p>

<sub><a href="README.md">English</a> &nbsp;·&nbsp; <strong>简体中文</strong></sub>

</div>

<br/>

## 核心能力

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>01 · 七类内置标注任务</h3>
      内置 <code>QUALITY</code>、<code>DIFFICULTY</code>、<code>CLASSIFICATION</code>、<code>SAFETY</code>、<code>REWARD</code>、<code>LANGUAGE</code> 与 <code>EMBEDDING</code> 七项任务，统一管理 Prompt 模板，并结合 <code>json-repair</code> 自动修复与解析结构化输出。
    </td>
    <td width="50%" valign="top">
      <h3>02 · 双推理后端支持</h3>
      既支持本地 GPU 批量推理（<code>unified_tagger_vllm</code>，涵盖张量并行、量化、分类与向量模式），也支持多线程并发调用任意 OpenAI 兼容远程接口（<code>unified_tagger_api</code>）。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>03 · 断点续跑与分批处理</h3>
      按 <code>--checkpoint_every</code> 周期持久化检查点数据与 JSON 状态文件，任务中断后重启可自动从断点续跑，全部完成后自动清理临时检查点文件。
    </td>
    <td width="50%" valign="top">
      <h3>04 · 向量存储与 Schema 格式化</h3>
      可将生成的稠密向量直接写入本地 <code>Faiss</code> 索引或分布式 <code>Milvus</code> 集合，并通过 <code>UnifiedDataFormatter</code> 对标注结果进行字段校验、分数规整与 JSON/JSONL 标准化输出。
    </td>
  </tr>
</table>

## 支持的标注任务

所有 7 类任务定义于 `TagMission`（`datatagger/settings/base_tagger_setting.py`），由 `TagMissionProcessor`（`datatagger/tagger/tag_missions.py`）执行解析：

| 任务 | 支持模式 | 说明 | 输出字段 |
|---|---|---|---|
| `QUALITY` | vLLM、API | 评估提问与回答质量并给出评分依据 | `input_quality`、`response_quality`、`input_quality_explanation`、`response_quality_explanation` |
| `DIFFICULTY` | vLLM、API | 提取用户意图、所需知识背景与难度评分 | `intent`、`knowledge`、`difficulty` |
| `CLASSIFICATION` | vLLM、API | 归类至 13 个任务主类与次级标签 | `task_category`、`other_task_category` |
| `SAFETY` | 仅 vLLM | MLCommons S1–S14 / Safe 安全分类（如 Llama Guard 3） | `safety` |
| `REWARD` | 仅 vLLM | 通过 vLLM `task="classify"` 调用奖励模型打分 | `instruct_reward` |
| `LANGUAGE` | 本地检测（双入口可用） | 基于 `lingua-language-detector` 离线识别语种 | `language` |
| `EMBEDDING` | vLLM、API | 生成文本向量并按需写入 Faiss 或 Milvus | 写入 Faiss / Milvus（按 `--dimension`） |

> [!NOTE]
> `SAFETY` 与 `REWARD` 仅支持 `unified_tagger_vllm`（在 `BaseUnifiedTagger` 中显式校验）。`LANGUAGE` 任务直接使用本地 `lingua-language-detector` 完成识别，不发起模型推理请求。

## 快速开始

### 1. 安装依赖

需要 Python `3.11+` 与 [`uv`](https://docs.astral.sh/uv/)：

```bash
git clone https://github.com/Tendo33/data-tagger.git
cd data-tagger
uv sync
```

### 2. 本地 vLLM 推理

运行单个本地 GPU 标注任务：

```bash
python -m datatagger.tagger.unified_tagger_vllm \
  --vllm_model_path /path/to/Qwen3-8B \
  --tag_mission QUALITY \
  --input_file data/input.jsonl \
  --output_file output/quality_results.jsonl \
  --prompt_field instruction \
  --output_field output \
  --batch_size 8 \
  --device 0
```

或串联运行全部 7 项标注任务及数据格式化（可参考 `.env.example` 在 `.env` 中配置模型路径）：

```bash
bash examples/vllm/run_all_taggers_vllm.sh
```

### 3. 远程 OpenAI 兼容 API 推理

```bash
cp .env.example .env
# 在 .env 中填入 OPENAI_API_KEY、OPENAI_BASE_URL、CHAT_MODEL_NAME、EMBEDDING_MODEL_NAME

python -m datatagger.tagger.unified_tagger_api \
  --api_model_name gpt-4 \
  --api_url https://api.openai.com \
  --api_key "$OPENAI_API_KEY" \
  --tag_mission QUALITY \
  --input_file data/input.jsonl \
  --output_file output/quality_results.jsonl \
  --prompt_field instruction \
  --output_field output
```

或运行多任务 API 流水线脚本（依次执行 `QUALITY`、`DIFFICULTY`、`CLASSIFICATION`、`LANGUAGE`、`EMBEDDING`）：

```bash
bash examples/api/run_all_taggers_api.sh
```

### 4. 向量入库与数据格式化

生成向量并写入本地 Faiss 索引：

```bash
python -m datatagger.tagger.unified_tagger_vllm \
  --vllm_model_path /path/to/Qwen3-Embedding-4B \
  --tag_mission EMBEDDING \
  --input_file data/documents.jsonl \
  --output_file output/embeddings.jsonl \
  --faiss_store_embeddings True \
  --dimension 2560
```

清洗、校验并标准化输出数据集（输出格式根据 `--output_file` 的 `.json` / `.jsonl` 后缀自动判断）：

```bash
python -m datatagger.formatter.data_formatter \
  --input_file data/tagged/final_tagged.json \
  --output_file data/tagged/final_tagged_formatted.jsonl \
  --prompt_field instruction \
  --output_field output
```

> [!TIP]
> 在全量批处理前，传入 `--debug True --log_level DEBUG --batch_size 1` 可仅针对前 100 条样本快速验证配置与输出字段。

## 架构与数据流

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#18181B', 'primaryTextColor': '#F4F4F5', 'primaryBorderColor': '#3F3F46', 'lineColor': '#71717A', 'secondaryColor': '#27272A', 'tertiaryColor': '#09090B', 'fontFamily': 'ui-sans-serif, system-ui, sans-serif'}}}%%
flowchart LR
    A["输入语料 (.json / .jsonl)"] --> B["BaseUnifiedTagger (批处理与检查点)"]
    B --> C["UnifiedTaggerVLLM (本地 GPU)"]
    B --> D["UnifiedTaggerAPI (HTTP 线程池)"]
    B --> E["Lingua 语言检测 (LANGUAGE)"]
    C --> F["TagMissionProcessor (json-repair)"]
    D --> F
    C -.-> G["Faiss / Milvus 向量库"]
    D -.-> G
    F --> H["UnifiedDataFormatter (字段校验)"]
    E --> H
    H --> I["标准化 SFT 数据集 (.json / .jsonl)"]

    classDef surface fill:#18181B,stroke:#3F3F46,color:#F4F4F5,stroke-width:1.2px
    classDef accent fill:#3B82F6,stroke:#3B82F6,color:#FFFFFF,stroke-width:1.2px
    class A,C,D,E,F,G,H,I surface
    class B accent
```

## 详细参考

<details>
<summary><strong>完整 CLI 参数说明（与 Pydantic Settings 源码一致）</strong></summary>

所有配置类均启用 `pydantic-settings` 的 `cli_parse_args=True`，支持通过 `--<参数名>` 或同名环境变量传入。

**通用标注参数（`BaseTaggerSettings`）**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--tag_mission` | `QUALITY`（必填） | `QUALITY`、`DIFFICULTY`、`CLASSIFICATION`、`SAFETY`、`LANGUAGE`、`REWARD`、`EMBEDDING` |
| `--input_file` | `None`（必填） | 输入 `.json` 或 `.jsonl` 数据路径 |
| `--output_file` | `None` | 输出路径；未指定时默认生成 `{input_base}_{mission}.jsonl` |
| `--prompt_field` | `instruction` | 输入记录中的提示词字段名 |
| `--output_field` | `response` | 输入记录中的模型回复字段名 |
| `--batch_size` | `100` | 单批处理样本数 |
| `--checkpoint_every` | `1000` | 每处理 N 条样本保存一次检查点 |
| `--enable_thinking` | `False` | 是否开启思考模式模板参数 |
| `--max_tokens` | `2048` | 单条生成最大 token 数 |
| `--temperature` | `0.8` | 采样温度（`0.0`–`2.0`） |
| `--repetition_penalty` | `1.0` | 重复惩罚系数 |
| `--dimension` | `2560` | 嵌入向量维度 |
| `--faiss_store_embeddings` | `False` | 是否将嵌入向量写入本地 Faiss |
| `--faiss_index_file` | `data/faiss.index` | 本地 Faiss 索引文件路径 |
| `--faiss_meta_file` | `data/faiss_meta.pkl` | 本地 Faiss 元数据文件路径 |
| `--milvus_store_embeddings` | `False` | 是否写入 Milvus（需额外安装 `pymilvus`） |
| `--milvus_host` / `--milvus_port` | `localhost` / `19530` | Milvus 服务地址与端口 |
| `--milvus_collection` | `embeddings` | 目标 Milvus 集合名 |
| `--debug` / `--log_level` | `False` / `INFO` | 仅处理前 100 条样本 / 设置 loguru 日志级别 |

**vLLM 专属参数（`TaggerSettingsVLLM`）**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--vllm_model_path` | `meta-llama/Meta-Llama-3-8B-Instruct` | 本地模型目录或 Hugging Face 模型 ID |
| `--device` | `0` | 使用的 CUDA 设备编号 |
| `--tensor_parallel_size` | `1` | 张量并行 GPU 数量 |
| `--dtype` | `auto` | 模型权重精度 |
| `--quantization` | `None` | 可选量化方式 |
| `--kv_cache_dtype` | `auto` | KV Cache 数据类型 |
| `--max_model_len` | `4096` | 最大上下文长度 |
| `--gpu_memory_utilization` | `0.95` | vLLM 显存占用上限比例 |

**API 专属参数（`TaggerSettingsAPI`）**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--api_model_name` | `Meta-Llama-3-8B-Instruct` | 远程接口模型名称 |
| `--api_url` | `""` | 服务根地址（自动拼接 `/v1/chat/completions` 或 `/v1/embeddings`） |
| `--api_key` | `""` | Bearer API Key |

**格式化工具参数（`BaseFormatterSettings`）**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--input_file` | *（必填）* | 输入 `.json`、`.jsonl` 或 `/dev/stdin` |
| `--output_file` | *（必填）* | 输出路径（按 `.json` / `.jsonl` 后缀自动识别格式） |
| `--batch_size` | `1000` | 流式写入批大小 |
| `--log_level` | `INFO` | 日志级别 |
| `--prompt_field` / `--output_field` | `instruction` / `output` | 从对话中提取与校验的提示/回复字段名 |

</details>

<details>
<summary><strong>环境变量与示例脚本索引</strong></summary>

`examples/` 下的脚本从 `.env` 读取以下变量（模板见 [`.env.example`](.env.example)）：

```bash
# OpenAI 兼容 API 配置
OPENAI_API_KEY=''
OPENAI_BASE_URL=''
EMBEDDING_API_KEY=''
EMBEDDING_BASE_URL=''
CHAT_MODEL_NAME=''
EMBEDDING_MODEL_NAME=''

# 本地 vLLM 模型路径
LLM_MODEL_PATH=''
REWARD_MODEL_PATH=''
EMBEDDING_MODEL_PATH=''
SAFETY_MODEL_PATH=''

# 数据集输入与输出路径
INPUT_FILE=''
OUTPUT_DIR=''
```

**内置示例脚本**

| 分类 | 脚本 |
|---|---|
| vLLM 单任务示例 | [`examples/vllm/quality_example.sh`](examples/vllm/quality_example.sh)、[`difficulty_example.sh`](examples/vllm/difficulty_example.sh)、[`classification_example.sh`](examples/vllm/classification_example.sh)、[`safety_example.sh`](examples/vllm/safety_example.sh)、[`reward_example.sh`](examples/vllm/reward_example.sh)、[`language_example.sh`](examples/vllm/language_example.sh)、[`embedding_example.sh`](examples/vllm/embedding_example.sh) |
| vLLM 全流程串联 | [`examples/vllm/run_all_taggers_vllm.sh`](examples/vllm/run_all_taggers_vllm.sh) |
| API 单任务示例 | [`examples/api/quality_example.sh`](examples/api/quality_example.sh)、[`difficulty_example.sh`](examples/api/difficulty_example.sh)、[`classification_example.sh`](examples/api/classification_example.sh)、[`language_example.sh`](examples/api/language_example.sh)、[`embedding_example.sh`](examples/api/embedding_example.sh) |
| API 全流程串联 | [`examples/api/run_all_taggers_api.sh`](examples/api/run_all_taggers_api.sh) |
| 数据格式化 | [`examples/run_formatter.sh`](examples/run_formatter.sh) |

</details>

<details>
<summary><strong>项目结构与常见问题排查</strong></summary>

**项目结构**

```text
data-tagger/
├── datatagger/
│   ├── tagger/        # BaseUnifiedTagger、UnifiedTaggerVLLM、UnifiedTaggerAPI、TagMissionProcessor
│   ├── settings/      # vLLM、API 与 Formatter 的 Pydantic 配置类
│   ├── formatter/     # UnifiedDataFormatter（字段校验与 JSON/JSONL 流式转换）
│   └── utils/         # api_utils、file_utils、faiss_utils、milvus_utils、prompt_utils、logger
├── examples/
│   ├── vllm/          # 本地 GPU 单任务与全流程脚本 run_all_taggers_vllm.sh
│   ├── api/           # 远程 API 单任务与全流程脚本 run_all_taggers_api.sh
│   └── run_formatter.sh
├── .env.example
└── pyproject.toml
```

**常见问题排查**

- **vLLM 显存不足（OOM）：** 调小 `--batch_size`、降低 `--gpu_memory_utilization`（如 `0.5`）、缩短 `--max_model_len`，或增大 `--tensor_parallel_size`。
- **API 地址拼接异常：** `--api_url` 应传入服务根地址（如 `https://api.openai.com`），`UnifiedTaggerAPI.get_api_url()` 会自动追加 `/v1/chat/completions` 与 `/v1/embeddings`。
- **向量维度不匹配：** 写入已有 Faiss 索引或 Milvus 集合前，请确认 `--dimension` 与所用嵌入模型的输出维度完全一致。
- **原始语料格式不规整：** 使用 `datatagger.formatter.data_formatter` 校验对话轮次（`human` / `gpt`）、规整数值评分范围，并将非法分类归并至 `Others`。

</details>

---

<div align="center">
  <sub>MIT License &copy; <a href="https://github.com/Tendo33">Simon Sun (Tendo33)</a> &nbsp;·&nbsp; <a href="LICENSE">LICENSE</a></sub>
</div>
