# sdsc3001-baseline

A FastAPI-based service for deploying large language models (LLMs) with OpenAI-compatible endpoints.

## Project Overview

This project provides a scalable solution for serving LLMs through both:
1. Custom `/generate` endpoint
2. OpenAI-compatible `/v1/chat/completions` endpoint

## Key Features

- **Model Agnostic**: Supports any Hugging Face `AutoModelForCausalLM`
- **Dual Endpoints**: 
  - Custom text generation
  - OpenAI-compatible streaming API
- **GPU Optimized**: 
  - Automatic device mapping
  - Memory-efficient loading
- **Configurable**: YAML-based configuration

## Installation

### Prerequisites
- Python ≥ 3.12
- NVIDIA GPU (recommended)
- CUDA-compatible environment

### Setup

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd sdsc3001-baseline
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   # Or if using pyproject.toml:
   pip install .
   ```

## Configuration

Edit `config.yaml` to customize:

```yaml
server:
  model: "Qwen/Qwen3-8B"  # Hugging Face model ID or local path
  dtype: "auto"          # torch_dtype ("auto", "bf16", "fp16", "fp32")
  trust_remote_code: true
  host: 0.0.0.0          # Bind address
  port: 8000             # Service port
```

## Running the Service

### Using CLI Generator (Recommended)
```bash
python cli_generator.py
# Output will show the exact uvicorn command
# Then run the displayed command, e.g.:
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 2
```

## Dependencies

Key packages from `pyproject.toml`:

| Package       | Version  | Purpose                     |
|---------------|----------|-----------------------------|
| accelerate    | ≥1.10.1  | Distributed training        |
| fastapi       | ≥0.117.1 | API framework               |
| torch         | ≥2.8.0   | Tensor computation          |
| transformers  | ≥4.56.2  | Model loading/inference     |
| uvicorn       | ≥0.36.0  | ASGI server                 |

## Troubleshooting

1. **CUDA Out of Memory**:
   - Reduce `max_tokens`
   - Use smaller model
   - Set `dtype: "fp16"` or `"bf16"`

2. **Model Loading Errors**:
   - Verify `trust_remote_code: true` for custom models
   - Check internet connection for HF Hub models

3. **Port Conflicts**:
   - Modify `port` in `config.yaml`
   - Ensure no other service is using the port