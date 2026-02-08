# Fine-tuning Llama 3.2 with Unsloth

## Overview

This project implements a reproducible, containerized pipeline for **supervised fine-tuning (SFT)** of Meta's **Llama 3.2 3B-Instruct** model using **LoRA** (Low-Rank Adaptation). The goal is to specialize a general-purpose LLM into a domain-specific conversational assistant by training it on custom Context/Response pairs, without requiring full-parameter retraining.

The entire workflow — from data ingestion to model inference — runs inside Docker containers with NVIDIA GPU passthrough, ensuring environment consistency and portability across machines.

## Technology Stack

| Technology | Role |
|---|---|
| **Llama 3.2 3B-Instruct** | Base foundation model (3 billion parameters). Pre-trained by Meta for instruction-following tasks. Used as the starting checkpoint for fine-tuning. |
| **Unsloth** | High-performance fine-tuning framework that patches HuggingFace Transformers internals to reduce VRAM usage and increase training throughput (up to 2x faster). Handles model loading with 4-bit quantization via `FastLanguageModel`. |
| **LoRA (via PEFT)** | Parameter-Efficient Fine-Tuning technique that freezes the base model weights and injects small trainable rank-decomposition matrices into the attention and feed-forward layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). This reduces trainable parameters from billions to a few million. |
| **bitsandbytes** | Provides 4-bit NormalFloat (NF4) quantization for model loading, drastically reducing GPU memory requirements while preserving model quality. |
| **TRL (SFTTrainer)** | HuggingFace's Transformer Reinforcement Learning library. `SFTTrainer` handles the supervised fine-tuning loop with support for chat template formatting, response-only loss masking, and evaluation during training. |
| **Transformers** | HuggingFace core library providing `TrainingArguments`, `DataCollatorForSeq2Seq`, tokenizer infrastructure, and the `pipeline` API used for inference. |
| **Datasets** | HuggingFace library for loading and preprocessing the CSV training data with parallel `map()` operations and automatic train/test splitting. |
| **Accelerate** | Handles device placement, mixed-precision training (FP16/BF16), and distributed training orchestration under the hood. |
| **PyTorch** | Underlying deep learning framework. Provides the tensor computation engine, autograd, and CUDA kernel execution. |
| **Docker + NVIDIA Container Toolkit** | Containerizes the full training and inference environment on top of `nvidia/cuda:12.1.1-devel-ubuntu22.04`, ensuring reproducible builds with GPU access via the NVIDIA Container Toolkit runtime. |
| **Docker Compose** | Orchestrates two services (`train` and `inference`) with volume mounts for data input and model output persistence. Uses deploy resource reservations for GPU passthrough. |

## Architecture

```
data/train.csv ──► Datasets (load + split) ──► Chat Template Formatting
                                                        │
                                          ┌─────────────▼──────────────┐
                                          │  Llama 3.2 3B (4-bit NF4) │
                                          │  + LoRA adapters (rank=16) │
                                          └─────────────┬──────────────┘
                                                        │
                                               SFTTrainer (TRL)
                                            response-only loss mask
                                           AdamW 8-bit · linear LR
                                                        │
                                                        ▼
                                          output/Llama-3.2-3B-trained/
                                                        │
                                                        ▼
                                            Inference (pipeline API)
```

## Project Structure

```
.
├── Dockerfile              # CUDA 12.1 + Python runtime image
├── docker-compose.yml      # Train and inference service definitions
├── requirements.txt        # Pinned Python dependencies
├── data/
│   └── train.csv           # Training data: Context,Response pairs
├── src/
│   ├── train.py            # Fine-tuning script (LoRA + SFTTrainer)
│   └── inference.py        # Inference script with test prompts
└── output/                 # Generated: trained model + checkpoints
```

## Usage

### 1. Prepare training data

Edit `data/train.csv` with domain-specific `Context,Response` pairs. Each row becomes a single-turn chat example formatted with the Llama 3.2 chat template.

### 2. Train

```bash
docker compose up train
```

The fine-tuned LoRA adapters and tokenizer are saved to `output/Llama-3.2-3B-trained/`.

### 3. Inference

```bash
docker compose run --rm inference
```

Runs a predefined set of test prompts against the trained model and prints responses with timing metrics.

## Training Configuration

| Parameter | Value | Description |
|---|---|---|
| `src_model` | `unsloth/Llama-3.2-3B-Instruct` | Base model checkpoint |
| `load_in_4bit` | `True` | NF4 quantization via bitsandbytes |
| `r` | `16` | LoRA rank (dimensionality of low-rank matrices) |
| `lora_alpha` | `16` | LoRA scaling factor |
| `max_steps` | `60` | Total training steps |
| `learning_rate` | `2e-4` | Peak learning rate with linear decay |
| `optim` | `adamw_8bit` | 8-bit AdamW optimizer for memory efficiency |
| `gradient_accumulation_steps` | `4` | Effective batch size = 2 × 4 = 8 |
| `max_seq_length` | `2048` | Maximum token sequence length |
| `bf16` / `fp16` | Auto-detected | Mixed-precision training based on GPU capability |

## Requirements

- Docker Engine with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- NVIDIA GPU with at least 8 GB VRAM (e.g., RTX 3060 or higher)
