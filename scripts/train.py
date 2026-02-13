#!/usr/bin/env python3
"""Train a LoRA adapter on a diffusion model using an image-caption dataset.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --model.pretrained_model_name_or_path runwayml/stable-diffusion-v1-5
    python scripts/train.py --help

The training script loads a pretrained Stable Diffusion model, injects LoRA
adapters into the UNet attention layers, and fine-tunes on the specified dataset.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed

from src.data.dataset import collate_fn, load_and_prepare_dataset
from src.models.lora import inject_lora_adapter, load_models
from src.training.trainer import LoRATrainer
from src.utils.helpers import deep_update, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML config file (default: config/default.yaml)",
    )

    # Allow overriding any config value via CLI
    parser.add_argument("--model.pretrained_model_name_or_path", type=str, default=None)
    parser.add_argument("--dataset.name", type=str, default=None)
    parser.add_argument("--dataset.train_data_dir", type=str, default=None)
    parser.add_argument("--training.output_dir", type=str, default=None)
    parser.add_argument("--training.num_train_epochs", type=int, default=None)
    parser.add_argument("--training.max_train_steps", type=int, default=None)
    parser.add_argument("--training.learning_rate", type=float, default=None)
    parser.add_argument("--training.train_batch_size", type=int, default=None)
    parser.add_argument("--training.mixed_precision", type=str, default=None)
    parser.add_argument("--training.seed", type=int, default=None)
    parser.add_argument("--lora.rank", type=int, default=None)
    parser.add_argument("--validation.prompt", type=str, default=None)
    parser.add_argument("--logging.report_to", type=str, default=None)

    return parser.parse_args()


def apply_cli_overrides(config: dict, args: argparse.Namespace) -> dict:
    """Apply command-line overrides to config dictionary."""
    overrides = {}
    for key, value in vars(args).items():
        if key == "config" or value is None:
            continue
        parts = key.split(".")
        d = overrides
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = value

    return deep_update(config, overrides)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    config = apply_cli_overrides(config, args)

    train_cfg = config["training"]
    lora_cfg = config["lora"]
    dataset_cfg = config["dataset"]
    log_cfg = config["logging"]

    # Setup output and logging directories
    output_dir = train_cfg["output_dir"]
    logging_dir = os.path.join(output_dir, log_cfg.get("logging_dir", "logs"))
    os.makedirs(output_dir, exist_ok=True)

    # Initialize Accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        mixed_precision=train_cfg.get("mixed_precision", "no"),
        log_with=log_cfg.get("report_to", "tensorboard"),
        project_config=ProjectConfiguration(project_dir=output_dir, logging_dir=logging_dir),
    )

    if train_cfg.get("seed") is not None:
        set_seed(train_cfg["seed"])

    logger.info("Starting LoRA fine-tuning workflow")

    # Step 1-2: Load models
    model_cfg = config["model"]
    components = load_models(
        pretrained_model_name_or_path=model_cfg["pretrained_model_name_or_path"],
        revision=model_cfg.get("revision"),
        variant=model_cfg.get("variant"),
    )

    # Step 3: Inject LoRA adapter
    inject_lora_adapter(
        unet=components.unet,
        rank=lora_cfg["rank"],
        alpha=lora_cfg.get("alpha", lora_cfg["rank"]),
        target_modules=lora_cfg.get("target_modules"),
        init_weights=lora_cfg.get("init_weights", "gaussian"),
    )

    # Move UNet to device
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
    components.unet.to(accelerator.device, dtype=weight_dtype)

    # Step 4: Prepare dataset
    with accelerator.main_process_first():
        train_dataset = load_and_prepare_dataset(
            tokenizer=components.tokenizer,
            dataset_name=dataset_cfg.get("name"),
            dataset_config_name=dataset_cfg.get("config_name"),
            train_data_dir=dataset_cfg.get("train_data_dir"),
            cache_dir=dataset_cfg.get("cache_dir"),
            image_column=dataset_cfg.get("image_column", "image"),
            caption_column=dataset_cfg.get("caption_column", "text"),
            resolution=dataset_cfg.get("resolution", 512),
            center_crop=dataset_cfg.get("center_crop", False),
            random_flip=dataset_cfg.get("random_flip", True),
            max_train_samples=dataset_cfg.get("max_train_samples"),
            seed=train_cfg.get("seed"),
        )

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=collate_fn,
        batch_size=train_cfg["train_batch_size"],
        num_workers=train_cfg.get("dataloader_num_workers", 0),
    )

    # Steps 5-8: Train
    trainer = LoRATrainer(
        unet=components.unet,
        vae=components.vae,
        text_encoder=components.text_encoder,
        noise_scheduler=components.noise_scheduler,
        train_dataloader=train_dataloader,
        accelerator=accelerator,
        config=config,
    )
    trainer.train()

    logger.info("Training complete!")


if __name__ == "__main__":
    main()
