# Kimi K2.5 Optimizer

Run **Kimi K2.5 (1.1T parameters)** on a single **RTX 3090** at **15+ TPS** with optimized RAM usage for MoE models.

## Features

- **Multi-Framework Support**: llama.cpp, SGLang, vLLM
- **Aggressive RAM Optimization**: LRU expert caching, memory-mapped loading
- **Speculative Decoding**: EAGLE-3 for 2-3x speedup
- **Full Test Suite**: Benchmarks, memory tracking, quality tests, stress tests
- **Optimized for Vast.ai**: Single Jupyter workflow notebook with toggles

## Quick Start

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and setup
cd kimi-k2-optimizer
uv sync

# Activate environment
source .venv/bin/activate

# Install Jupyter kernel
uv run ipython kernel install --user --name=kimi-k2
```

## Usage

### Workflow notebook

One notebook covers setup, optional Hugging Face download, GGUF notes, **llama.cpp** / **SGLang** / **vLLM** benchmarks (each gated by flags), comparison charts, and stress tests.

```bash
jupyter notebook notebooks/kimi_k2_workflow.ipynb
```

Edit the **toggles** in the first code cell (`RUN_DOWNLOAD`, `RUN_LLamacpp`, `RUN_SGLANG`, `RUN_VLLM`, `RUN_COMPARISON`, `RUN_STRESS`). Benchmark sections write JSON under `RESULTS_DIR` (default `/workspace/results` or set `KIMI_RESULTS`). Models default to `KIMI_MODELS` / `/workspace/models`; GGUF path via `KIMI_GGUF` or the `GGUF_PATH` cell.

Sections: Environment → Config → Download → GGUF (llama.cpp) → Helpers → Benchmarks → Comparison → Stress → Cleanup.

## Project Structure

```
kimi-k2-optimizer/
├── pyproject.toml           # uv dependencies
├── notebooks/               # Jupyter workflow for Vast.ai / local GPU
│   └── kimi_k2_workflow.ipynb
├── src/                     # Source code
│   ├── frameworks/          # llama.cpp, SGLang, vLLM wrappers
│   ├── optimization/        # RAM manager, quantizer, mmap loader
│   ├── testing/            # Benchmark, memory, quality, stress tests
│   └── utils/              # Config, downloader, reporting
└── tests/                   # Test suite
```

## RAM Optimization Strategy

For **Kimi K2.5 (1.1T parameters, 384 experts)**:

| RAM Available | Cache Size | Strategy |
|--------------|------------|----------|
| 64GB | 20 experts | Conservative caching |
| 128GB | 100 experts | Balanced caching |
| 256GB+ | 200+ experts | Aggressive caching |

## Expected Performance (RTX 3090)

| Framework | Quantization | TPS | VRAM | Quality |
|-----------|--------------|-----|------|---------|
| llama.cpp | IQ4_XS | 8-12 | 16GB | 95% |
| llama.cpp+SD | Q4_K_M | 12-18 | 20GB | 97% |
| SGLang | FP8 | 10-15 | 20GB | 98% |
| **SGLang+EAGLE3** | FP8 | **20-30** | 20GB | 98% |
| vLLM | AWQ | 8-12 | 22GB | 96% |

## Configuration

Edit `config.json` or use environment variables:

```json
{
  "model_name": "moonshotai/Kimi-K2.5",
  "quantization": "Q4_K_M",
  "vram_gb": 24,
  "ram_gb": 128,
  "llamacpp_layers": 25,
  "sglang_spec_steps": 5,
  "sglang_draft_model": "lightseekorg/kimi-k2.5-eagle3"
}
```

## Testing

```bash
# Run all tests
uv run pytest

# Run specific test category
uv run pytest -m "not slow"
uv run pytest -m "gpu"
uv run pytest tests/test_optimization.py
```

## Vast.ai Deployment

1. **Create Instance**: RTX 3090 or equivalent
2. **Template**: PyTorch with CUDA 12.1
3. **Disk**: 100GB minimum
4. **RAM**: 128GB recommended

### Run on Vast.ai

```bash
# SSH into instance
ssh root@<instance-ip>

# Clone repository
git clone <repo-url>
cd kimi-k2-optimizer

# Setup environment
uv sync

# Launch Jupyter
uv run jupyter notebook --ip=0.0.0.0 --port=8888 --no-browser
```

## Development

```bash
# Install dev dependencies
uv sync --extra dev

# Format code
uv run black src/
uv run isort src/

# Type checking
uv run mypy src/

# Lint
uv run ruff check src/
```

## License

MIT License - See LICENSE file

## Acknowledgments

- [llama.cpp](https://github.com/ggerganov/llama.cpp) by Georgi Gerganov
- [SGLang](https://github.com/sgl-project/sglang) by LMSYS
- [vLLM](https://github.com/vllm-project/vllm) by vLLM Team
- [Kimi K2.5](https://huggingface.co/moonshotai/Kimi-K2.5) by Moonshot AI
