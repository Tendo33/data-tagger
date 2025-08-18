# data-tagger

[English](./README.md)

<div align="center">

强大的多任务数据标注工具，专为大规模数据集设计。

![Python Version](https://img.shields.io/badge/python-3.11+-blue.svg)
![License](https://img.shields.io/github/license/Tendo33/data-tagger)
![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)

</div>

## 特性

- **多任务支持**：7种内置标注任务（质量评估、难度分析、分类、安全检测、奖励打分、语言识别、向量生成）
- **双推理模式**：本地VLLM模型 + 远程API服务
- **高性能**：批量处理，支持检查点恢复
- **向量存储**：集成Faiss（本地）和Milvus（分布式）向量数据库
- **灵活配置**：命令行参数和环境变量
- **易于扩展**：模块化设计，支持自定义任务
- **数据格式化**：内置数据清洗和转换工具

## 快速开始

### 安装

```bash
git clone <repository-url>
cd data-tagger
uv sync
```

### 使用VLLM（本地模型）

```bash
# 运行所有任务
bash examples/vllm/run_all_taggers_vllm.sh

# 单个任务
python -m datatagger.tagger.unified_tagger_vllm \
  --vllm_model_path /path/to/model \
  --tag_mission QUALITY \
  --input_file data.jsonl \
  --output_file output.jsonl
```

### 使用API（远程模型）

```bash
# 配置API凭据
cp .env.example .env
# 编辑.env文件，填入API设置

# 运行所有任务
bash examples/api/run_all_taggers_api.sh

# 单个任务
python -m datatagger.tagger.unified_tagger_api \
  --api_model_name gpt-4 \
  --tag_mission QUALITY \
  --input_file data.jsonl \
  --output_file output.jsonl
```

## 支持的任务

| 任务 | 描述 | 主要输出字段 |
|------|------|-------------|
| `QUALITY` | 对话质量评估（1-5分） | `input_quality`, `response_quality`, `*_explanation` |
| `DIFFICULTY` | 任务难度分析（0-5分） | `difficulty` (0-5 float) |
| `CLASSIFICATION` | 意图分类 | `task_category`, `other_task_category` |
| `SAFETY` | 内容安全检测 | `safety` (仅VLLM) |
| `REWARD` | 响应奖励打分 | `instruct_reward` (0-5 float, 仅VLLM) |
| `LANGUAGE` | 语言识别 | `language` (ISO代码) |
| `EMBEDDING` | 向量嵌入生成 | `embedding`, `min_neighbor_distance`, `repeat_count` |

## 配置

### 环境变量

```bash
# API设置
API_MODEL_NAME=gpt-4
API_URL=https://api.openai.com/v1/chat/completions
API_KEY=your_key_here

# VLLM设置
VLLM_MODEL_PATH=/path/to/model
TENSOR_PARALLEL_SIZE=1
GPU_MEMORY_UTILIZATION=0.9
```

### 关键参数

| 参数 | 描述 | 必填 |
|------|------|------|
| `--tag_mission` | 任务类型 | ✅ |
| `--input_file` | 输入文件路径 | ✅ |
| `--output_file` | 输出文件路径 | ✅ |
| `--prompt_field` | 提示字段名 | ✅ |
| `--batch_size` | 批量大小 | ❌ |
| `--checkpoint_every` | 检查点频率 | ❌ |
| `--dimension` | 嵌入维度 | ❌ (EMBEDDING任务) |
| `--faiss_store_embeddings` | 存储嵌入到Faiss | ❌ |
| `--milvus_store_embeddings` | 存储嵌入到Milvus | ❌ |

## 数据格式化

清洗和标准化数据：

```bash
python -m datatagger.formatter.data_formatter \
  --input_file raw_data.json \
  --output_file clean_data.jsonl \
  --save_as jsonl
```

## 性能

| 任务 | VLLM (Qwen3-8B) | API (GPT-4) |
|------|------------------|-------------|
| 质量评估 | 120 样本/分钟 | 80 样本/分钟 |
| 分类 | 150 样本/分钟 | 100 样本/分钟 |
| 向量生成 | 80 样本/分钟 | N/A |

## 故障排除

### 常见问题

1. **内存问题（VLLM）**：减少`--batch_size`，使用`--tensor_parallel_size`，或调整`--gpu_memory_utilization`
2. **API限流**：增加`--retry_delay`，减少`--batch_size`，或配置`--max_requests_per_minute`
3. **模型加载**：检查模型路径和GPU可用性
4. **文件格式错误**：处理前使用数据格式化工具，验证JSON/JSONL格式
5. **嵌入存储问题**：验证维度一致性，检查数据库连接

### 调试模式

```bash
--log_level DEBUG --debug --batch_size 1
```

### 高级示例

#### 带存储的嵌入生成
```bash
python -m datatagger.tagger.unified_tagger_vllm \
  --vllm_model_path /path/to/Qwen3-Embedding-4B \
  --tag_mission EMBEDDING \
  --input_file data/documents.jsonl \
  --output_file output/embeddings.jsonl \
  --faiss_store_embeddings \
  --dimension 1536
```

#### 通过API进行质量评估
```bash
python -m datatagger.tagger.unified_tagger_api \
  --api_model_name gpt-4 \
  --api_url https://api.example.com \
  --api_key your_api_key \
  --tag_mission QUALITY \
  --input_file data/input.jsonl \
  --output_file output/quality_results.jsonl
```

## 开发

```bash
# 设置开发环境
uv sync --dev
pip install -e .

# 运行测试
pytest tests/

# 格式化代码
black datatagger/ && isort datatagger/
```

## 许可证

MIT许可证 - 详见[LICENSE](LICENSE)文件

## 贡献

1. Fork仓库
2. 创建功能分支
3. 提交更改
4. 添加测试
5. 提交Pull Request

---

<div align="center">

data-tagger社区用❤️制作

</div>