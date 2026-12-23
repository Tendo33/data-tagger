# data-tagger Development Guide

## Project Overview

**data-tagger** is an efficient, flexible, multi-task batch data labeling tool designed for large-scale dataset processing. It provides comprehensive solutions for quality assessment, difficulty evaluation, intent classification, safety detection, reward scoring, language identification, and embedding generation.

### Key Features
- **Multi-task Support**: 7 built-in labeling tasks (QUALITY, DIFFICULTY, CLASSIFICATION, SAFETY, REWARD, LANGUAGE, EMBEDDING)
- **Dual Inference Modes**: Local VLLM models + Remote API services
- **Vector Storage**: Faiss (local) and Milvus (distributed) integration
- **Batch Processing**: Configurable batch sizes with checkpointing
- **Data Formatting**: Built-in data cleaning and conversion tools

## Development Commands

### Environment Setup
```bash
# Install dependencies
uv sync

# Create virtual environment and install
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
uv sync
```

### Running Tagger Tasks

#### VLLM Mode (Local GPU Inference)
```bash
# Quality assessment example
python -m datatagger.tagger.unified_tagger_vllm \
  --vllm_model_path /path/to/Qwen3-8B \
  --tag_mission QUALITY \
  --input_file data/input.jsonl \
  --output_file output/quality_results.jsonl \
  --batch_size 8 \
  --device 0

# Embedding generation with storage
python -m datatagger.tagger.unified_tagger_vllm \
  --vllm_model_path /path/to/Qwen3-Embedding-4B \
  --tag_mission EMBEDDING \
  --input_file data/documents.jsonl \
  --output_file output/embeddings.jsonl \
  --faiss_store_embeddings \
  --dimension 1536
```

#### API Mode (Remote Inference)
```bash
# Quality assessment via API
python -m datatagger.tagger.unified_tagger_api \
  --api_model_name gpt-4 \
  --api_url https://api.example.com \
  --api_key your_api_key \
  --tag_mission QUALITY \
  --input_file data/input.jsonl \
  --output_file output/quality_results.jsonl
```

#### Data Formatting
```bash
# Clean and format data
python -m datatagger.formatter.data_formatter \
  --input_file raw_data.json \
  --output_file formatted_data.jsonl
```

### Testing and Development
```bash
# Run individual examples
bash examples/vllm/quality_example.sh
bash examples/api/classification_example.sh

# Run all taggers sequentially
bash examples/vllm/run_all_taggers_vllm.sh
bash examples/api/run_all_taggers_api.sh
```

## Architecture Overview

### Core Components

#### 1. Tagger Modules (`datatagger/tagger/`)
- **BaseUnifiedTagger** (`base_tagger.py`): Abstract base class with checkpoint management, vector storage integration, and language detection
- **UnifiedTaggerVLLM** (`unified_tagger_vllm.py`): Local GPU inference implementation
- **UnifiedTaggerAPI** (`unified_tagger_api.py`): Remote API service implementation
- **TagMissionProcessor** (`tag_missions.py`): Mission-specific prompt generation and response parsing

#### 2. Settings (`datatagger/settings/`)
- **BaseTaggerSettings** (`base_tagger_setting.py`): Base configuration with mission types, batch processing, and storage options
- **VLLMTaggerSettings** (`tagger_settings_vllm.py`): VLLM-specific configuration (GPU, tensor parallelism, model paths)
- **APITaggerSettings** (`tagger_settings_api.py`): API-specific configuration (endpoints, rate limiting, retries)

#### 3. Utilities (`datatagger/utils/`)
- **file_utils.py**: Checkpoint management, dataset loading/saving, JSON/JSONL processing
- **api_utils.py**: HTTP client with retry logic, rate limiting, error handling
- **faiss_utils.py** / **milvus_utils.py**: Vector database clients for embedding storage
- **prompt_utils.py**: Mission-specific prompt templates and response parsing
- **logger.py**: Structured logging configuration

#### 4. Data Formatter (`datatagger/formatter/`)
- **DataFormatter** (`data_formatter.py`): Data cleaning, format conversion, field validation

### Task Types and Output Fields

| Task | Description | Key Output Fields |
|------|-------------|------------------|
| **QUALITY** | Dialogue quality assessment | `input_quality`, `response_quality`, `*_explanation` |
| **DIFFICULTY** | Difficulty evaluation | `difficulty` (0-5 float) |
| **CLASSIFICATION** | Intent classification | `task_category`, `other_task_category` |
| **SAFETY** | Safety detection | `safety` (VLLM only) |
| **REWARD** | Reward scoring | `instruct_reward` (0-5 float, VLLM only) |
| **LANGUAGE** | Language identification | `language` (ISO codes) |
| **EMBEDDING** | Embedding generation | `embedding`, `min_neighbor_distance`, `repeat_count` |

### Data Flow
1. **Input**: JSON/JSONL files with text data
2. **Processing**: Batch processing through tagger modules with checkpointing
3. **Inference**: VLLM (local) or API (remote) model calls
4. **Storage**: Optional embedding storage in Faiss/Milvus
5. **Output**: Enhanced JSONL with tagging results

## Important Implementation Details

### Configuration Management
- Uses `pydantic-settings` for configuration classes
- Environment variables named after the settings fields (e.g. `API_KEY`, `MILVUS_HOST`)
- `.env` is only read by the shell scripts in `examples/`; its template is `.env.example`
- Command-line arguments override configuration files
- Automatic output file naming based on mission type

### Checkpoint System
- Automatic checkpointing every N batches (configurable)
- Resume from interrupted processing
- Separate checkpoint data and state files
- Automatic cleanup on successful completion

### Vector Storage Integration
- **Faiss**: Local vector storage for similarity search
- **Milvus**: Distributed vector database for large-scale deployments
- Automatic client initialization based on configuration
- Similarity analysis and deduplication features

### Language Detection
- Uses `lingua-language-detector` for accurate language identification
- Built-in support for all major languages
- Automatic detector initialization for LANGUAGE missions

### API Mode Restrictions
- Safety and reward tasks are restricted to VLLM mode only
- Rate limiting and retry logic for API calls
- Configurable timeouts and error handling

## Development Guidelines

### Code Structure
- Follow modular design with clear separation of concerns
- Use type hints throughout the codebase
- Implement comprehensive error handling
- Use structured logging for debugging and monitoring

### Adding New Tasks
1. Extend `TagMission` enum in `base_tagger_setting.py`
2. Add prompt templates in `prompt_utils.py`
3. Implement response parsing in `TagMissionProcessor`
4. Update documentation and examples

### Performance Considerations
- Choose appropriate batch sizes based on hardware
- Monitor GPU memory usage for VLLM mode
- Use tensor parallelism for large models
- Implement proper rate limiting for API calls

### Testing
- Test with example scripts in `examples/` directory
- Verify output formats and field names
- Test checkpoint/resume functionality
- Validate vector storage operations

## Configuration Files

### Environment Variables
```bash
# API Configuration
API_KEY=your_api_key_here
API_URL=https://api.example.com/v1

# Milvus Configuration
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_COLLECTION=embeddings

# Logging
LOG_LEVEL=INFO
```

### Project Dependencies
- **faiss-cpu**: Vector similarity search
- **vllm**: Local GPU inference
- **lingua-language-detector**: Language identification
- **pydantic-settings**: Configuration management
- **loguru**: Structured logging
- **json-repair**: JSON data repair utilities

## Common Issues and Solutions

### Memory Issues (VLLM)
- Reduce batch size (`--batch_size 1`)
- Use tensor parallelism (`--tensor_parallel_size 2`)
- Adjust GPU memory utilization (`--gpu_memory_utilization 0.5`)

### API Rate Limiting
- Reduce batch size (`--batch_size 1`)
- Failed requests are retried up to 5 times with exponential back-off (`max_retries` in `datatagger/utils/api_utils.py`); there is no CLI flag for retry delay or request rate

### File Format Errors
- Use data formatter before processing
- Validate JSON/JSONL format
- Check field names and data types

### Embedding Storage Issues
- Verify dimension consistency
- Check database connectivity
- Monitor storage usage and indexing

## Getting Help

1. **Documentation**: Check `docs/` directory for comprehensive guides
2. **Examples**: Review `examples/` directory for practical usage
3. **Configuration**: Use `--help` flag for command-line options
4. **Issues**: Check GitHub issues for common problems and solutions
