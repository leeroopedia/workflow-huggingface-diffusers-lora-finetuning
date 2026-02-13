# Diffusers LoRA Fine-Tuning

> Parameter-efficient fine-tuning of Stable Diffusion models on custom image-caption datasets using LoRA adapters.

## Overview

### What is this?

This workflow fine-tunes a pretrained text-to-image diffusion model (Stable Diffusion) to generate images in a specific style or domain, without modifying the original model weights. It uses Low-Rank Adaptation (LoRA), which injects small trainable matrices into the model's attention layers, so the resulting adapter is only a few megabytes instead of several gigabytes.

### Why use this?

Full fine-tuning of a diffusion model requires large amounts of GPU memory and storage, and risks destroying the model's general capabilities. LoRA solves both problems: it trains less than 1% of the model's parameters, runs on a single consumer GPU, and produces a lightweight adapter file that can be loaded on top of any compatible base model at inference time. Multiple LoRA adapters can even be combined with different weights.

### When to use this?

Use this workflow when you have a dataset of images paired with text captions and want the model to learn a new visual style, domain, or concept. It is the right choice when full fine-tuning is too expensive, or when you want to maintain the base model's general capabilities while adding specialized knowledge.

**Example use cases:**
- Adapting to a specific artistic style (anime, watercolor, pixel art)
- Training on domain-specific imagery (medical scans, satellite photos, product images)
- Teaching the model new visual concepts or characters
- Creating personalized image generators from curated datasets

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with 16+ GB VRAM (24 GB recommended for batch size > 1)
- CUDA 11.8+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-diffusers-lora-finetuning.git
cd workflow-huggingface-diffusers-lora-finetuning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train with default config (naruto-blip-captions dataset)
python scripts/train.py --config config/default.yaml

# Train with a custom dataset and validation prompt
python scripts/train.py --config config/default.yaml \
    --dataset.name "your-username/your-dataset" \
    --validation.prompt "a painting in my custom style" \
    --training.num_train_epochs 20

# Generate images with trained adapter
python scripts/inference.py \
    --base_model stable-diffusion-v1-5/stable-diffusion-v1-5 \
    --lora_path outputs/lora-finetuned \
    --prompt "a naruto character, anime style"
```

---

## Project Structure

```
workflow-huggingface-diffusers-lora-finetuning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Training hyperparameters and settings
├── src/
│   ├── data/
│   │   └── dataset.py          # Dataset loading, transforms, tokenization
│   ├── models/
│   │   └── lora.py             # Model loading and LoRA adapter injection
│   ├── training/
│   │   ├── trainer.py          # Training loop orchestration
│   │   └── validation.py       # Validation image generation and logging
│   └── utils/
│       └── helpers.py          # Config loading and utilities
└── scripts/
    ├── train.py                # Main training entry point
    ├── inference.py            # Generate images with trained LoRA
    └── export.py               # Merge LoRA into base model or push to Hub
```

**Why this structure?** The repository follows standard ML training project conventions, separating data handling, model definition, training logic, and entry-point scripts. This makes it straightforward to extend (e.g., adding SDXL support) without restructuring.

---

## Configuration

All settings live in `config/default.yaml`. Any value can be overridden from the command line using dot notation:

```bash
python scripts/train.py --config config/default.yaml --training.learning_rate 5e-5 --lora.rank 8
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.pretrained_model_name_or_path` | Base model from HuggingFace Hub | `stable-diffusion-v1-5/stable-diffusion-v1-5` |
| `lora.rank` | LoRA rank (adapter capacity) | `4` |
| `lora.alpha` | LoRA scaling factor | `4` |
| `lora.target_modules` | Attention layers to adapt | `[to_k, to_q, to_v, to_out.0]` |
| `dataset.name` | HuggingFace dataset ID | `lambdalabs/naruto-blip-captions` |
| `dataset.resolution` | Training image resolution | `512` |
| `training.learning_rate` | Learning rate | `1e-4` |
| `training.train_batch_size` | Per-device batch size | `4` |
| `training.num_train_epochs` | Number of training epochs | `10` |
| `training.mixed_precision` | Mixed precision mode | `fp16` |
| `training.lr_scheduler` | LR schedule type | `cosine` |
| `noise.snr_gamma` | Min-SNR loss weighting (null to disable) | `null` |
| `validation.prompt` | Prompt for validation images | `null` |
| `checkpointing.every_n_steps` | Checkpoint frequency | `500` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows 8 steps, handled automatically by `scripts/train.py`:

1. **Environment Setup** -- Initializes distributed training via Accelerate, sets random seeds, configures logging and experiment tracking.

2. **Model Loading** -- Downloads the pretrained Stable Diffusion components (UNet, VAE, text encoder, tokenizer, noise scheduler) and freezes all base parameters.

3. **LoRA Adapter Injection** -- Creates low-rank adapter layers and injects them into the UNet's attention Q/K/V/Out projections. Only these adapter weights are trainable.

4. **Dataset Preparation** -- Loads image-caption pairs, applies image transforms (resize, crop, flip, normalize), and tokenizes captions with the CLIP tokenizer.

5. **Training Configuration** -- Sets up the AdamW optimizer (with optional 8-bit variant), learning rate scheduler, and prepares all components for distributed training.

6. **Training Loop** -- For each batch: encodes images to latents via the frozen VAE, samples noise and timesteps, computes the noise prediction through the LoRA-adapted UNet, and backpropagates the MSE loss through the LoRA parameters only.

7. **Validation** -- Periodically generates sample images using the current LoRA weights with fixed prompts, logging results to TensorBoard or Weights & Biases.

8. **Export and Save** -- Saves the trained LoRA adapter as a `pytorch_lora_weights.safetensors` file (typically 3-50 MB depending on rank).

### Using a Local Dataset

Organize your data in the [ImageFolder format](https://huggingface.co/docs/datasets/image_dataset#imagefolder):

```
my_dataset/
├── metadata.jsonl
├── image_001.png
├── image_002.png
└── ...
```

Where `metadata.jsonl` contains:
```json
{"file_name": "image_001.png", "text": "a description of the first image"}
{"file_name": "image_002.png", "text": "a description of the second image"}
```

Then train:
```bash
python scripts/train.py --config config/default.yaml --dataset.name null --dataset.train_data_dir ./my_dataset
```

### Multi-GPU Training

Use Accelerate's launcher for multi-GPU training:

```bash
accelerate launch --multi_gpu scripts/train.py --config config/default.yaml
```

### Inference with Trained LoRA

```bash
python scripts/inference.py \
    --base_model stable-diffusion-v1-5/stable-diffusion-v1-5 \
    --lora_path outputs/lora-finetuned \
    --prompt "your prompt here" \
    --num_images 4 \
    --seed 42 \
    --lora_scale 0.8
```

### Merging LoRA into Base Model

To create a standalone model with LoRA weights permanently fused:

```bash
python scripts/export.py \
    --base_model stable-diffusion-v1-5/stable-diffusion-v1-5 \
    --lora_path outputs/lora-finetuned \
    --output_dir outputs/merged \
    --mode merge
```

---

## References

- [HuggingFace Diffusers LoRA Training Guide](https://huggingface.co/docs/diffusers/training/lora)
- [PEFT: Parameter-Efficient Fine-Tuning](https://huggingface.co/docs/peft)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Diffusers Library](https://github.com/huggingface/diffusers)

---

## License

Apache License 2.0 -- see the [Diffusers license](https://github.com/huggingface/diffusers/blob/main/LICENSE) for details.
