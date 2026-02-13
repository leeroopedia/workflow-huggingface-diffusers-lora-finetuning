#!/usr/bin/env python3
"""Export LoRA weights or merge them into a base model.

Usage:
    # Export standalone LoRA weights (already done during training)
    python scripts/export.py --base_model stable-diffusion-v1-5/stable-diffusion-v1-5 --lora_path outputs/lora-finetuned --output_dir outputs/merged --mode merge

    # Push LoRA weights to HuggingFace Hub
    python scripts/export.py --base_model stable-diffusion-v1-5/stable-diffusion-v1-5 --lora_path outputs/lora-finetuned --mode push --hub_repo_id username/my-lora
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from diffusers import DiffusionPipeline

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
        "--base_model",
        type=str,
        required=True,
        help="Base model ID or path",
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        required=True,
        help="Path to trained LoRA weights directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/exported",
        help="Output directory for merged model",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["merge", "push"],
        default="merge",
        help="Export mode: 'merge' saves merged pipeline, 'push' uploads LoRA to Hub",
    )
    parser.add_argument("--hub_repo_id", type=str, default=None, help="Hub repository ID for push mode")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    logger.info(f"Loading base model: {args.base_model}")
    pipeline = DiffusionPipeline.from_pretrained(args.base_model, torch_dtype=torch_dtype)

    logger.info(f"Loading LoRA weights from: {args.lora_path}")
    pipeline.load_lora_weights(args.lora_path)

    if args.mode == "merge":
        logger.info("Fusing LoRA weights into base model...")
        pipeline.fuse_lora()
        pipeline.unload_lora_weights()

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving merged pipeline to {output_dir}")
        pipeline.save_pretrained(str(output_dir), safe_serialization=True)
        logger.info("Merged model saved successfully")

    elif args.mode == "push":
        if args.hub_repo_id is None:
            raise ValueError("--hub_repo_id is required for push mode")

        logger.info(f"Pushing LoRA weights to Hub: {args.hub_repo_id}")
        from huggingface_hub import upload_folder

        upload_folder(
            repo_id=args.hub_repo_id,
            folder_path=args.lora_path,
            commit_message="Upload LoRA adapter weights",
        )
        logger.info(f"LoRA weights pushed to https://huggingface.co/{args.hub_repo_id}")


if __name__ == "__main__":
    main()
