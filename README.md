<div align="center">

<img src="docs/assets/hero.webp" alt="data-tagger" width="100%" />

<br />

<h3>Batch multi-task dataset tagging, vector indexing, and SFT schema formatting powered by local vLLM or OpenAI-compatible APIs.</h3>

<p>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/version-v0.1.0-3B82F6?style=flat&labelColor=0D1117" alt="Version v0.1.0" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-1F2937?style=flat&labelColor=0D1117&logo=python&logoColor=E5E7EB" alt="Python 3.11+" /></a>
  <a href="datatagger/tagger/"><img src="https://img.shields.io/badge/inference-vLLM%20%C2%B7%20OpenAI%20API-1F2937?style=flat&labelColor=0D1117" alt="vLLM and OpenAI-compatible API" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-1F2937?style=flat&labelColor=0D1117" alt="MIT License" /></a>
</p>

<p>
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#highlights">Highlights</a> &nbsp;·&nbsp;
  <a href="#supported-missions">Missions</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#reference">Reference</a>
</p>

<sub><strong>English</strong> &nbsp;/&nbsp; <a href="README_CN.md">简体中文</a></sub>

<br />

<img src="docs/assets/showcase.webp" alt="data-tagger CLI Showcase" width="100%" />

</div>

## Highlights

- **Seven built-in tagging missions** — Covers `QUALITY`, `DIFFICULTY`, `CLASSIFICATION`, `SAFETY`, `REWARD`, `LANGUAGE`, and `EMBEDDING` with structured prompt templates and automatic `json-repair` response parsing.
- **Dual inference backends** — Runs local GPU batch inference through `vLLM` (`unified_tagger_vllm`, supporting tensor parallelism, quantization, classify, and embedding modes) or concurrent HTTP requests against any OpenAI-compatible endpoint (`unified_tagger_api`).
- **Checkpointed batch execution** — Persists incremental checkpoints and JSON state every `--checkpoint_every` records, resuming interrupted runs automatically on restart and cleaning up temporary artifacts on completion.
- **Vector indexing & SFT schema formatting** — Inserts dense embeddings directly into local `Faiss` indexes or distributed `Milvus` collections, and normalizes tagged JSON/JSONL corpora into validated SFT schemas via `UnifiedDataFormatter`.

## Supported Missions

All 7 missions are defined in `TagMission` (`datatagger/settings/base_tagger_setting.py`) and processed by `TagMissionProcessor` (`datatagger/tagger/tag_missions.py`):

| Mission | Mode Support | Description | Output Fields |
| --- | --- | --- | --- |
| `QUALITY` | vLLM, API | Evaluates prompt and response quality with explanations | `input_quality`, `response_quality`, `input_quality_explanation`, `response_quality_explanation` |
| `DIFFICULTY` | vLLM, API | Infers user intent, required knowledge, and difficulty rating | `intent`, `knowledge`, `difficulty` |
| `CLASSIFICATION` | vLLM, API | Classifies prompts across 13 task categories + secondary tags | `task_category`, `other_task_category` |
| `SAFETY` | vLLM only | MLCommons S1–S14 / Safe classification (e.g., Llama Guard 3) | `safety` |
| `REWARD` | vLLM only | Reward model scoring via vLLM `task="classify"` | `instruct_reward` |
| `LANGUAGE` | Local (both entrypoints) | Offline language identification via `lingua-language-detector` | `language` |
| `EMBEDDING` | vLLM, API | Generates embeddings and optionally inserts into Faiss or Milvus | Stored in Faiss / Milvus (`--dimension`) |

> [!NOTE]
> `SAFETY` and `REWARD` are restricted to `unified_tagger_vllm` (enforced by `BaseUnifiedTagger`). `LANGUAGE` runs locally through `lingua-language-detector` without invoking an LLM.

## Quick Start

### 1. Install Dependencies

Requires Python `3.11+` and [`uv`](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/Tendo33/data-tagger.git
cd data-tagger
uv sync
```

### 2. Local vLLM Inference

Run a single mission locally on GPU:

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

Or run the full 7-mission + formatter pipeline (configure paths in `.env` from `.env.example`):

```bash
bash examples/vllm/run_all_taggers_vllm.sh
```

### 3. Remote OpenAI-Compatible API Inference

```bash
cp .env.example .env
# Fill OPENAI_API_KEY, OPENAI_BASE_URL, CHAT_MODEL_NAME, EMBEDDING_MODEL_NAME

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

Or run the multi-mission API script (`QUALITY`, `DIFFICULTY`, `CLASSIFICATION`, `LANGUAGE`, `EMBEDDING`):

```bash
bash examples/api/run_all_taggers_api.sh
```

### 4. Embedding Storage & Data Formatting

Store embeddings in local Faiss:

```bash
python -m datatagger.tagger.unified_tagger_vllm \
  --vllm_model_path /path/to/Qwen3-Embedding-4B \
  --tag_mission EMBEDDING \
  --input_file data/documents.jsonl \
  --output_file output/embeddings.jsonl \
  --faiss_store_embeddings True \
  --dimension 2560
```

Clean, validate, and normalize tagged datasets (output format is inferred automatically from `.json` or `.jsonl` suffix):

```bash
python -m datatagger.formatter.data_formatter \
  --input_file data/tagged/final_tagged.json \
  --output_file data/tagged/final_tagged_formatted.jsonl \
  --prompt_field instruction \
  --output_field output
```

> [!TIP]
> Pass `--debug True --log_level DEBUG --batch_size 1` to smoke-test any mission on only the first 100 samples before launching a full-corpus job.

## Architecture

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#111827', 'primaryTextColor': '#F9FAFB', 'primaryBorderColor': '#374151', 'lineColor': '#6B7280', 'secondaryColor': '#1F2937', 'tertiaryColor': '#0D1117', 'fontFamily': 'ui-sans-serif, system-ui, sans-serif'}}}%%
flowchart LR
    A["Input Corpus (.json / .jsonl)"] --> B["BaseUnifiedTagger (Batch + Checkpoints)"]
    B --> C["UnifiedTaggerVLLM (Local GPU)"]
    B --> D["UnifiedTaggerAPI (HTTP ThreadPool)"]
    B --> E["Lingua Detector (LANGUAGE)"]
    C --> F["TagMissionProcessor (json-repair)"]
    D --> F
    C -.-> G["Faiss / Milvus Vector Store"]
    D -.-> G
    F --> H["UnifiedDataFormatter (Schema Validation)"]
    E --> H
    H --> I["Standardized SFT Dataset (.json / .jsonl)"]

    classDef surface fill:#111827,stroke:#374151,color:#F9FAFB,stroke-width:1.2px
    classDef accent fill:#3B82F6,stroke:#3B82F6,color:#FFFFFF,stroke-width:1.2px
    class A,C,D,E,F,G,H,I surface
    class B accent
```

## Reference

### Included Example Scripts

| Category | Scripts |
| --- | --- |
| vLLM Single Tasks | [`examples/vllm/quality_example.sh`](examples/vllm/quality_example.sh), [`difficulty_example.sh`](examples/vllm/difficulty_example.sh), [`classification_example.sh`](examples/vllm/classification_example.sh), [`safety_example.sh`](examples/vllm/safety_example.sh), [`reward_example.sh`](examples/vllm/reward_example.sh), [`language_example.sh`](examples/vllm/language_example.sh), [`embedding_example.sh`](examples/vllm/embedding_example.sh) |
| vLLM Full Pipeline | [`examples/vllm/run_all_taggers_vllm.sh`](examples/vllm/run_all_taggers_vllm.sh) |
| API Single Tasks | [`examples/api/quality_example.sh`](examples/api/quality_example.sh), [`difficulty_example.sh`](examples/api/difficulty_example.sh), [`classification_example.sh`](examples/api/classification_example.sh), [`language_example.sh`](examples/api/language_example.sh), [`embedding_example.sh`](examples/api/embedding_example.sh) |
| API Full Pipeline | [`examples/api/run_all_taggers_api.sh`](examples/api/run_all_taggers_api.sh) |
| Data Formatter | [`examples/run_formatter.sh`](examples/run_formatter.sh) |

<details>
<summary><strong>CLI Parameters Reference (Verified from Pydantic Settings)</strong></summary>

Settings are parsed via `pydantic-settings` (`cli_parse_args=True`), so every field below can be passed as `--<flag>` or via matching environment variables.

**Shared Tagger Options (`BaseTaggerSettings`)**

| Flag | Default | Description |
| --- | --- | --- |
| `--tag_mission` | `QUALITY` (required) | `QUALITY`, `DIFFICULTY`, `CLASSIFICATION`, `SAFETY`, `LANGUAGE`, `REWARD`, `EMBEDDING` |
| `--input_file` | `None` (required) | Input `.json` or `.jsonl` dataset path |
| `--output_file` | `None` | Output path; defaults to `{input_base}_{mission}.jsonl` |
| `--prompt_field` | `instruction` | Prompt column name in input records |
| `--output_field` | `response` | Assistant response column name in input records |
| `--batch_size` | `100` | Records processed per batch |
| `--checkpoint_every` | `1000` | Save checkpoint state/data every N records |
| `--enable_thinking` | `False` | Enable model thinking template kwarg |
| `--max_tokens` | `2048` | Max generated tokens per request |
| `--temperature` | `0.8` | Sampling temperature (`0.0`–`2.0`) |
| `--repetition_penalty` | `1.0` | Sampling repetition penalty |
| `--dimension` | `2560` | Embedding vector dimension |
| `--faiss_store_embeddings` | `False` | Store embeddings in local Faiss index |
| `--faiss_index_file` | `data/faiss.index` | Local Faiss index file path |
| `--faiss_meta_file` | `data/faiss_meta.pkl` | Local Faiss metadata pickle path |
| `--milvus_store_embeddings` | `False` | Store embeddings in Milvus (requires `pymilvus`) |
| `--milvus_host` / `--milvus_port` | `localhost` / `19530` | Milvus server connection |
| `--milvus_collection` | `embeddings` | Target Milvus collection name |
| `--debug` / `--log_level` | `False` / `INFO` | Process first 100 samples / set loguru verbosity |

**vLLM-Specific Options (`TaggerSettingsVLLM`)**

| Flag | Default | Description |
| --- | --- | --- |
| `--vllm_model_path` | `meta-llama/Meta-Llama-3-8B-Instruct` | Local model directory or Hugging Face repo ID |
| `--device` | `0` | CUDA device index |
| `--tensor_parallel_size` | `1` | Tensor parallel GPU count |
| `--dtype` | `auto` | Model weights dtype |
| `--quantization` | `None` | Optional vLLM quantization method |
| `--kv_cache_dtype` | `auto` | KV cache precision |
| `--max_model_len` | `4096` | Maximum context length |
| `--gpu_memory_utilization` | `0.95` | Fraction of GPU memory allocated to vLLM |

**API-Specific Options (`TaggerSettingsAPI`)**

| Flag | Default | Description |
| --- | --- | --- |
| `--api_model_name` | `Meta-Llama-3-8B-Instruct` | Remote model identifier |
| `--api_url` | `""` | Base URL (automatically appends `/v1/chat/completions` or `/v1/embeddings`) |
| `--api_key` | `""` | Bearer API key |

**Formatter Options (`BaseFormatterSettings`)**

| Flag | Default | Description |
| --- | --- | --- |
| `--input_file` | *(required)* | Input `.json`, `.jsonl`, or `/dev/stdin` |
| `--output_file` | *(required)* | Output path (`.json` or `.jsonl` inferred from suffix) |
| `--batch_size` | `1000` | Streaming write batch size |
| `--log_level` | `INFO` | Logging level |
| `--prompt_field` / `--output_field` | `instruction` / `output` | Field names extracted/validated from conversations |

</details>

<details>
<summary><strong>Environment Variables, Project Layout &amp; Troubleshooting</strong></summary>

**Environment Variables (`.env`)**

Variables read by the shell scripts in `examples/` (template in [`.env.example`](.env.example)):

```bash
# OpenAI-compatible API
OPENAI_API_KEY=''
OPENAI_BASE_URL=''
EMBEDDING_API_KEY=''
EMBEDDING_BASE_URL=''
CHAT_MODEL_NAME=''
EMBEDDING_MODEL_NAME=''

# Local vLLM model paths
LLM_MODEL_PATH=''
REWARD_MODEL_PATH=''
EMBEDDING_MODEL_PATH=''
SAFETY_MODEL_PATH=''

# Dataset paths
INPUT_FILE=''
OUTPUT_DIR=''
```

**Project Layout**

```text
data-tagger/
├── datatagger/
│   ├── tagger/        # BaseUnifiedTagger, UnifiedTaggerVLLM, UnifiedTaggerAPI, TagMissionProcessor
│   ├── settings/      # Pydantic CLI/env settings for vLLM, API, and Formatter
│   ├── formatter/     # UnifiedDataFormatter (schema validation & JSON/JSONL streaming)
│   └── utils/         # api_utils, file_utils, faiss_utils, milvus_utils, prompt_utils, logger
├── examples/
│   ├── vllm/          # Local GPU mission scripts & chained run_all_taggers_vllm.sh
│   ├── api/           # Remote API mission scripts & chained run_all_taggers_api.sh
│   └── run_formatter.sh
├── .env.example
└── pyproject.toml
```

**Troubleshooting**

- **GPU OOM in vLLM mode:** Lower `--batch_size`, reduce `--gpu_memory_utilization` (e.g. `0.5`), lower `--max_model_len`, or increase `--tensor_parallel_size`.
- **API URL path mismatch:** Pass the server root (e.g. `https://api.openai.com`) to `--api_url` — `UnifiedTaggerAPI.get_api_url()` automatically appends `/v1/chat/completions` and `/v1/embeddings`.
- **Embedding dimension mismatch:** Ensure `--dimension` matches your embedding model's output size before inserting into an existing Faiss index or Milvus collection.
- **Malformed input records:** Run `datatagger.formatter.data_formatter` to normalize conversation turns (`human` / `gpt`), clamp score fields, and filter invalid category labels.

</details>

---

<div align="center">
  <sub>MIT License &copy; <a href="https://github.com/Tendo33">Simon Sun (Tendo33)</a> &nbsp;·&nbsp; <a href="LICENSE">LICENSE</a></sub>
</div>
